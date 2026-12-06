---
name: carbin-navigation
description: Use the Carbin navigation MCP tools to find places, preview a driving route, start simulated cabin navigation, or check a previous navigation submission by operation ID.
---

# Carbin Navigation

Identify the user's goal before choosing a tool. Use the tool schemas exposed by the MCP host for argument details.

| User goal | Tool | Decision |
| --- | --- | --- |
| Find or identify a place | `navigation_search_places` | Search for the place or address. Use the user's city if known. |
| Check a route, distance, or driving time | `navigation_plan_route` | Preview the route and report the requested estimates. Treat a question about driving time as a preview, even if it describes a complete trip. |
| Start navigation | `navigation_apply_route` | Submit when the user clearly requests a start and the route inputs are resolved. A separate preview is optional. |
| Check a previous submission | `navigation_get_receipt` | Look up the original `operation_id` from the submission. |

## Resolve places and preserve stop order

- Supply an explicit origin and at least one stop for route previews and submissions. Use an origin established in the conversation if it still applies. Ask for it if it is missing. List waypoints in the user's order, with the final destination last.
- Preserve qualifiers such as a campus, terminal, or entrance. Search only when useful for identifying a place. If multiple candidates fit or the route tool asks for confirmation, show the relevant names and addresses and ask the user to pick or provide a precise address or coordinates. The first search result alone is insufficient evidence of a match.
- If a city-specific search resolves a place outside the configured city, use its confirmed coordinates for routing. The search tool's city override applies only to that search.
- If the server rejects a start because another trip is in progress, report the conflict. Changes to an existing trip and cancellations require a separate control in the cabin app.

## Report the submission outcome

- When `navigation_apply_route` returns `status: completed` and a non-null `receipt`, report that the workflow confirmed the submission. Use the returned `route` for details about the currently applied route. If `summary.outcome` is `partial` because traffic data was unavailable, report the confirmed route and mention the missing traffic data separately.
- When the result is `needs_reconciliation`, or `completed` with a null `receipt`, report that confirmation is pending. If an `operation_id` is available, look up that operation with `navigation_get_receipt`. A result of `found: true` confirms that the adapter saved a receipt. Workflow confirmation may still be pending. A result of `found: false` leaves the outcome uncertain. Avoid resubmitting while the original outcome is unresolved.
- If the submission fails, explain the reason from the tool result. For `summary.reason_code: place_confirmation_required`, ask for the missing place detail before trying again.

## Examples

- “How long would it take to go from the office to the supermarket and then home?” With the three places resolved, call `navigation_plan_route` with the office as `origin` and the supermarket followed by home in `stops`. Report the estimated driving time. The user asked for a preview.
- “Did that navigation start?” The submission returned `needs_reconciliation`, and looking up its `operation_id` returned `found: true`. Say, “The navigation adapter saved a receipt. The cabin is still waiting to confirm that the route took effect.”
