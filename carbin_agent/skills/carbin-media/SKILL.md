---
name: carbin-media
description: Use the Carbin NetEase Cloud Music MCP to play a requested song or playlist, resolve song versions across turns, or check playback.
---

# Carbin Media

## Submit playback

- For a song name, call `media_play_song` with `title` and any `artist` or `album` the user specified. When you have a confirmed song ID or share link, pass it as `reference` by itself.
- For a playlist, use `media_play_playlist` with its confirmed ID or full share link. If the user names a playlist whose reference is unavailable in the conversation or their saved preferences, ask for its full share link.
- For a question about the current song or whether music is playing, call `media_get_state`.

## Resolve multiple song versions

- When `media_play_song` returns `ambiguous`, show a short numbered list of candidates using the artist and album details that distinguish them. Keep the IDs and displayed order in the conversation so the user can say “第二个” or “《The Moment》那版”.
- If the reply identifies one candidate, call `media_play_song` with that candidate's `id` as `reference`. If the reply still fits several versions or the previous list is unclear, ask one targeted question. Start a new lookup when the user asks for a different song.
- Use a saved default version only when the user previously set it for this song and the current request is consistent with it. A choice for the current request applies to that request.
- For `song_not_found`, say the search produced no exact match and ask for the detail most likely to help. For `search_unavailable`, use an already confirmed `reference` if available. Otherwise, tell the user the search is temporarily unavailable.

## Report the playback outcome

- A `submitted` result means Windows accepted the playback request. Check `media_get_state` to see what the client is playing. If the client may still be opening, one brief follow-up check is enough before reporting the submission as pending confirmation.
- Confirm a requested song is playing when the state is `playing`, the title matches, and any artist known for the selection also matches. For a result based on a song ID or playlist link, use any known metadata to check the current track. The playback bar reports song title and artist. Limit claims about album version, song ID, or playlist identity to what the available evidence confirms.
- If the requested track is loaded and the state is `paused`, report that it is paused. If the current track differs or playback state is unavailable, report the submission as unconfirmed. Query state in response to later status questions so that checking an earlier submission preserves the current queue.

For example, “我想听孙燕姿的《遇见》” supplies `title="遇见"` and `artist="孙燕姿"`. If the user selects 《The Moment》 from the returned candidates, use that candidate's ID for playback. For “播放孙燕姿《The Moment》里的《遇见》”, include `album="The Moment"` on the initial call.
