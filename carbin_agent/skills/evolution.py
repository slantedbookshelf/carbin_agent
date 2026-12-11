"""Versioned Skill artifacts and the feedback, evaluation, and release lifecycle."""

from collections.abc import Awaitable, Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath
import re
import sqlite3
from typing import Any
from uuid import uuid4


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def artifact(name: str, description: str, files: dict[str, str]) -> dict:
    _validate_files(files)
    if not re.fullmatch(r"[a-z][a-z0-9-]{0,63}", name) or not description.strip():
        raise ValueError("Skill 名称或描述无效")
    payload = {
        "schema_version": 2, "format": "agent-skill", "name": name,
        "description": description, "files": dict(files),
    }
    return {**payload, "content_sha256": sha256(_json(payload).encode("utf-8")).hexdigest()}


def _validate_files(files: dict[str, str]) -> None:
    if not isinstance(files, dict) or "SKILL.md" not in files:
        raise ValueError("Skill 需要包含 SKILL.md")
    total_bytes = 0
    for name, content in files.items():
        path = PurePosixPath(name)
        if (
            path.as_posix() != name or not re.fullmatch(r"[a-zA-Z0-9_/.-]+", name)
            or name.startswith("/") or ".." in path.parts
            or not name.endswith(".md") or not isinstance(content, str) or not content.strip()
        ):
            raise ValueError("Skill 文件必须是带内容的相对 Markdown 路径")
        total_bytes += len(content.encode("utf-8"))
    if total_bytes > 64 * 1024:
        raise ValueError("Skill 文件总大小不能超过 64 KiB")


def validate_artifact(value: dict) -> dict:
    if not isinstance(value, dict) or not isinstance(value.get("name"), str) or not isinstance(value.get("description"), str):
        raise ValueError("Skill artifact 格式无效")
    expected = artifact(value["name"], value["description"], value.get("files"))
    if value != expected:
        raise ValueError("Skill artifact 的格式或内容摘要无效")
    return expected


def _rule_block(rule_id: str) -> re.Pattern:
    if not re.fullmatch(r"[A-Z][A-Z0-9]*(?:-[A-Z0-9]+)+", rule_id) or len(rule_id) > 64:
        raise ValueError("rule_id 需要使用大写规则标识")
    return re.compile(
        rf"<!-- evoagent:learned:{rule_id}:start -->\n.*?\n<!-- evoagent:learned:{rule_id}:end -->",
        re.DOTALL,
    )


def has_rule(value: dict, rule_id: str) -> bool:
    return _rule_block(rule_id).search(value["files"]["SKILL.md"]) is not None


@dataclass(frozen=True)
class SkillBinding:
    role: str
    stage: str
    task_type: str

    @property
    def key(self) -> str:
        return f"{self.role}:{self.stage}:{self.task_type}"


@dataclass(frozen=True)
class Decision:
    allowed: bool
    rework: tuple[str, ...] = ()

    @classmethod
    def from_dict(cls, value: dict) -> "Decision":
        allowed, rework = value.get("allowed"), value.get("rework", [])
        if type(allowed) is not bool or not isinstance(rework, (list, tuple)) or (
            any(not isinstance(item, str) or not item for item in rework) or (allowed and rework)
        ):
            raise ValueError("评估结论格式无效")
        return cls(allowed, tuple(sorted(set(rework))))

    def to_dict(self) -> dict:
        return {"allowed": self.allowed, "rework": list(self.rework)}


@dataclass(frozen=True)
class ReviewExample:
    case_id: str
    group: str
    inputs: dict
    expected: Decision


SkillReviewer = Callable[[dict, dict], Awaitable[Decision]]


class SkillStore:
    def __init__(self, path: str | Path) -> None:
        self._db = sqlite3.connect(path, isolation_level=None)
        self._db.row_factory = sqlite3.Row
        self._db.execute("PRAGMA foreign_keys = ON")
        self._db.executescript("""
            CREATE TABLE IF NOT EXISTS skill_versions (
                version_id TEXT PRIMARY KEY, binding TEXT NOT NULL, parent_id TEXT REFERENCES skill_versions,
                artifact TEXT NOT NULL, feedback_id TEXT UNIQUE
            );
            CREATE TABLE IF NOT EXISTS skill_active (
                binding TEXT PRIMARY KEY, version_id TEXT NOT NULL REFERENCES skill_versions
            );
            CREATE TABLE IF NOT EXISTS skill_feedback (
                feedback_id TEXT PRIMARY KEY, binding TEXT NOT NULL, version_id TEXT NOT NULL REFERENCES skill_versions,
                observation TEXT NOT NULL, kind TEXT NOT NULL, rule_id TEXT NOT NULL, evidence TEXT NOT NULL,
                inputs TEXT NOT NULL, expected TEXT NOT NULL,
                UNIQUE (binding, observation, rule_id, kind)
            );
            CREATE TABLE IF NOT EXISTS skill_evaluations (
                version_id TEXT NOT NULL REFERENCES skill_versions, evaluator TEXT NOT NULL,
                report TEXT NOT NULL, PRIMARY KEY (version_id, evaluator)
            );
            CREATE TABLE IF NOT EXISTS skill_releases (
                sequence INTEGER PRIMARY KEY, binding TEXT NOT NULL, version_id TEXT NOT NULL REFERENCES skill_versions,
                previous_id TEXT REFERENCES skill_versions, action TEXT NOT NULL, evaluator TEXT
            );
        """)

    def close(self) -> None:
        self._db.close()

    @contextmanager
    def _write(self) -> Iterator[None]:
        with self._db:
            self._db.execute("BEGIN IMMEDIATE")
            yield

    def seed(self, binding: SkillBinding, baseline: dict) -> dict:
        with self._write():
            if version := self.active(binding):
                return version
            version = self._insert(binding.key, None, validate_artifact(baseline))
            self._release(binding.key, version["version_id"], None, "seed")
            return version

    def version(self, version_id: str) -> dict:
        row = self._db.execute("SELECT * FROM skill_versions WHERE version_id = ?", (version_id,)).fetchone()
        if row is None:
            raise ValueError(f"找不到 Skill 版本 {version_id}")
        return dict(row) | {"artifact": validate_artifact(json.loads(row["artifact"]))}

    def active(self, binding: SkillBinding) -> dict | None:
        active = self._db.execute("SELECT version_id FROM skill_active WHERE binding = ?", (binding.key,)).fetchone()
        return self.version(active["version_id"]) if active else None

    def baseline_version(self, binding: SkillBinding) -> dict:
        row = self._db.execute(
            "SELECT version_id FROM skill_versions WHERE binding = ? AND parent_id IS NULL", (binding.key,),
        ).fetchone()
        if row is None:
            raise ValueError("请先初始化该 Skill")
        return self.version(row["version_id"])

    def active_for(self, binding: SkillBinding, evaluator: str) -> dict:
        active = self.active(binding)
        if active is None:
            raise ValueError("请先初始化该 Skill")
        if active["parent_id"] is not None and not self._db.execute(
            "SELECT 1 FROM skill_releases WHERE version_id = ? AND action = 'activate' AND evaluator = ?",
            (active["version_id"], evaluator),
        ).fetchone():
            raise ValueError("当前启用版本需要在所用模型和评测模式下通过评测")
        return active

    def _insert(self, binding: str, parent_id: str | None, value: dict, feedback_id: str | None = None) -> dict:
        version_id = uuid4().hex
        self._db.execute(
            "INSERT INTO skill_versions VALUES (?, ?, ?, ?, ?)",
            (version_id, binding, parent_id, _json(value), feedback_id),
        )
        return self.version(version_id)

    def feedback(
        self, version_id: str, observation: str, kind: str, rule_id: str, evidence: str,
        inputs: dict, observed: Decision, expected: Decision,
    ) -> str:
        _rule_block(rule_id)
        if not observation.strip() or not evidence.strip() or len(evidence) > 240 or evidence.splitlines() != [evidence]:
            raise ValueError("反馈需有运行标识和 1 到 240 字符的单行证据")
        if kind == "missed_issue":
            valid = observed.allowed and not expected.allowed
        elif kind == "false_positive":
            valid = not observed.allowed and expected.allowed
        else:
            raise ValueError("只有漏判和误判反馈可生成 Skill 候选")
        if not valid:
            raise ValueError("反馈类型与实际、预期结论不匹配")
        binding = self.version(version_id)["binding"]
        with self._write():
            row = self._db.execute(
                "SELECT * FROM skill_feedback WHERE binding = ? AND observation = ? AND rule_id = ? AND kind = ?",
                (binding, observation, rule_id, kind),
            ).fetchone()
            payload = (version_id, evidence, _json(inputs), _json(expected.to_dict()))
            if row:
                if tuple(row[key] for key in ("version_id", "evidence", "inputs", "expected")) != payload:
                    raise ValueError("该运行已有同规则的反馈")
                return row["feedback_id"]
            feedback_id = uuid4().hex
            self._db.execute(
                "INSERT INTO skill_feedback VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (feedback_id, binding, version_id, observation, kind, rule_id, *payload[1:]),
            )
            return feedback_id

    def _feedback(self, feedback_id: str) -> sqlite3.Row:
        row = self._db.execute("SELECT * FROM skill_feedback WHERE feedback_id = ?", (feedback_id,)).fetchone()
        if row is None:
            raise ValueError(f"找不到反馈 {feedback_id}")
        return row

    def auto(self, feedback_id: str, guidance: Mapping[str, Mapping[str, str]]) -> dict:
        with self._write():
            row = self._feedback(feedback_id)
            previous = self._db.execute(
                "SELECT version_id FROM skill_versions WHERE feedback_id = ?", (feedback_id,),
            ).fetchone()
            if previous:
                return self.version(previous["version_id"])
            base = self.version(row["version_id"])
            self._require_active(base["binding"], base["version_id"])
            value = base["artifact"]
            files = value["files"]
            markdown = files["SKILL.md"]
            rule_id = row["rule_id"]
            block = _rule_block(rule_id)
            if row["kind"] == "missed_issue":
                templates = guidance.get(base["binding"], {})
                if rule_id not in templates or block.search(markdown):
                    raise ValueError("该规则缺少可用模板，或已经存在")
                updated = (
                    markdown.rstrip() + f"\n\n<!-- evoagent:learned:{rule_id}:start -->\n"
                    f"## {rule_id}\n\n{templates[rule_id]}\n<!-- evoagent:learned:{rule_id}:end -->\n"
                )
            else:
                updated, count = block.subn("", markdown)
                if count != 1:
                    raise ValueError("需要定位到唯一一个已学习规则")
                updated = updated.rstrip() + "\n"
            candidate = artifact(value["name"], value["description"], files | {"SKILL.md": updated})
            return self._insert(base["binding"], base["version_id"], candidate, feedback_id)

    def propose(self, binding: SkillBinding, value: dict) -> dict:
        with self._write():
            active = self.active(binding)
            value = validate_artifact(value)
            if active is None or active["artifact"]["name"] != value["name"]:
                raise ValueError("候选 Skill 与指定角色用途不匹配")
            if value["content_sha256"] == active["artifact"]["content_sha256"]:
                raise ValueError("候选 Skill 内容没有变化")
            return self._insert(binding.key, active["version_id"], value)

    async def evaluate(
        self, candidate_id: str, evaluator: str, examples: Sequence[ReviewExample], review: SkillReviewer,
    ) -> dict:
        candidate = self.version(candidate_id)
        parent_id = candidate["parent_id"]
        if parent_id is None:
            raise ValueError("请选择一个待评测的候选版本")
        self._require_active(candidate["binding"], parent_id)
        baseline = self.version(parent_id)["artifact"]
        cases = list(examples)
        if feedback_id := candidate["feedback_id"]:
            feedback = self._feedback(feedback_id)
            cases.append(ReviewExample(
                feedback_id, "feedback", json.loads(feedback["inputs"]),
                Decision.from_dict(json.loads(feedback["expected"])),
            ))
        if not {"holdout", "regression"} <= {case.group for case in cases}:
            raise ValueError("评测需要包含独立样本和回归样本")
        observations = []
        for case in cases:
            before = await review(baseline, case.inputs)
            after = await review(candidate["artifact"], case.inputs)
            observations.append({
                "case_id": case.case_id, "group": case.group, "expected": case.expected.to_dict(),
                "before": before.to_dict(), "after": after.to_dict(),
                "before_correct": before == case.expected, "after_correct": after == case.expected,
            })
        passed = all(item["after_correct"] for item in observations) and any(
            item["group"] == "holdout" and not item["before_correct"] for item in observations
        )
        report = {"candidate_id": candidate_id, "baseline_id": parent_id, "evaluator": evaluator,
                  "passed": passed, "cases": observations}
        with self._write():
            self._require_active(candidate["binding"], parent_id)
            self._db.execute(
                "INSERT INTO skill_evaluations VALUES (?, ?, ?) "
                "ON CONFLICT(version_id, evaluator) DO UPDATE SET report = excluded.report",
                (candidate_id, evaluator, _json(report)),
            )
        return report

    def activate(self, version_id: str, evaluator: str) -> dict:
        with self._write():
            version = self.version(version_id)
            self._require_active(version["binding"], version["parent_id"])
            row = self._db.execute(
                "SELECT report FROM skill_evaluations WHERE version_id = ? AND evaluator = ?", (version_id, evaluator),
            ).fetchone()
            if row is None or not json.loads(row["report"])["passed"]:
                raise ValueError("候选版本尚未通过所选评测")
            self._release(version["binding"], version_id, version["parent_id"], "activate", evaluator)
            return version

    def rollback(self, binding: SkillBinding) -> dict:
        with self._write():
            active = self.active(binding)
            if active is None or active["parent_id"] is None:
                raise ValueError("当前 Skill 已处于初始版本")
            previous = self.version(active["parent_id"])
            self._release(binding.key, previous["version_id"], active["version_id"], "rollback")
            return previous

    def _require_active(self, binding: str, version_id: str | None) -> None:
        row = self._db.execute("SELECT version_id FROM skill_active WHERE binding = ?", (binding,)).fetchone()
        if row is None or row["version_id"] != version_id:
            raise ValueError("已启用 Skill 已更新，请以当前版本重新生成候选")

    def _release(
        self, binding: str, version_id: str, previous_id: str | None, action: str, evaluator: str | None = None,
    ) -> None:
        self._db.execute(
            "INSERT INTO skill_active VALUES (?, ?) ON CONFLICT(binding) DO UPDATE SET version_id = excluded.version_id",
            (binding, version_id),
        )
        self._db.execute(
            "INSERT INTO skill_releases (binding, version_id, previous_id, action, evaluator) VALUES (?, ?, ?, ?, ?)",
            (binding, version_id, previous_id, action, evaluator),
        )
