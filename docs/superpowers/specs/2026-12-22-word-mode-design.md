# Word mode — design

> Update: Moonshine/Piper voices were removed during implementation; Kitten (pico, nano) is the only neural engine. Moonshine-specific notes below are historical. Words are tracked by content (index + normalized text), not a `spokenUpTo` offset, so edits and Stop mid-word neither repeat nor chop words.

## Intent

Conversation through VOX lags because the listener waits for the whole sentence to be typed. Word mode speaks each word the moment it is finished, so the listener hears you as you type. Pace is set only by typing speed.

## Goals

- Toggle button switches between normal mode (today's behaviour) and word mode.
- In word mode, each completed word is spoken as its own utterance, in order, as soon as it is typed.
- Words never cut each other off or overlap; if typing outruns speech they play back to back.

## Non-goals

- Grouping words into phrases for better intonation (explicitly rejected: one word at a time).
- Unsaying a word after it is spoken.
- Changing normal mode.

## Anti-goals

- Any delay beyond one word's synthesis time (e.g. waiting for the previous word to finish playing before synthesizing the next).
- A word spoken twice, skipped, or out of order.

## Constraints

- Mobile keyboards report keys as "Unidentified" (keyCode 229) and autocorrect rewrites the word at the space, so boundaries must be read from the textarea value on `input`, not from `keydown`.
- `speak()` currently calls `stop()` first; word mode must not.
- Kitten wrapper (`loadKitten`) resets its playhead (`at`) and `AbortController` per `say()` call; Moonshine's `say()` already queues after `playbackTail`, and Kitten's worker already serializes requests FIFO.

## Approaches

1. **Fire-and-queue (chosen).** On each boundary, call `say(word)` immediately with no stop. Synthesis of word N+1 overlaps playback of word N; all words share one playhead. Latency ≈ one word's synthesis time.
2. Serial await — synthesize next word only after previous finishes playing. Simpler, but adds synthesis time between words when typing fast. Rejected: violates "only typing speed".
3. System voice for word mode — instant, no model, OS queues. Rejected as primary: robotic, iOS drops utterances. Kept as the existing failure fallback.

## Design

- **Toggle (my call):** `WORDS` button in the Speak/Stop/Clear row, `aria-pressed`, inverted colours when on, persisted in `localStorage.wordMode`. Header mode text gets a ` / WORDS` suffix when on.
- **Boundary (my call):** whitespace or `. , ! ? ; :` typed after a word. Track `spokenUpTo` (index into the textarea value). On `input` (skip while `isComposing`), every complete token between `spokenUpTo` and the last boundary is spoken in order, then `spokenUpTo` advances. Reading on `input` means the autocorrected word is what gets spoken.
- **Editing back (my call):** if the value shrinks below `spokenUpTo`, clamp `spokenUpTo` to the new length, so a retyped word is spoken again when its boundary is typed.
- **Enter / Speak (my call):** speak the unspoken tail (if any), save the whole box to history, clear the box, reset `spokenUpTo`. Tapping a history item speaks it whole, normal-mode style.
- **Stop:** cancels all queued and playing words; marks everything currently in the box as spoken so nothing replays.
- **Kitten wrapper:** playhead shared across `say()` calls (`at = max(at, ctx.currentTime)`); one AbortController per call kept in a set so `stop()` aborts all; short gap between back-to-back words (~0.1 s, my call — tune by ear).
- **Fallback:** a failed word falls back to `systemSay(word)` (speechSynthesis queues natively). Guard so a burst of failures triggers one `loadVoice` reload, not one per word — needed regardless, since two concurrent `loadVoice` calls for the same id leak the first engine. Re-speak via system voice kept in both modes (user decision): losing a word mid-conversation is worse than a voice switch.
- **No voice loaded:** word mode uses the system voice per word.

## Left to the builder

- Whether the Moonshine 10 s stall timer runs per word or once per burst.
- AudioContext recreate check (`ctx.state !== 'running'`) must not run mid-queue in a way that drops scheduled words; only recreate when nothing is playing.
- e2e checks in `test/e2e.mjs`: typing `"hi there "` in word mode plays two buffers without pressing Enter; Stop mid-queue silences; normal mode still waits for Enter. Log per-word latency for pico vs nano.
