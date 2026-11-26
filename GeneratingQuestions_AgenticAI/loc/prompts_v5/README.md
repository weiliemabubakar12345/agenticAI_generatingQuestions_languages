# Revised copies of some templates (2026-11-24, damida) — NOT the templates of the paper

Used only when `GENQ_PROMPTS_OVERRIDE=loc/prompts_v5` is set (loc/prompt_loader.py). loc/prompts is unchanged.
Proposed for discussion with Weiliem after the Qwen3.8 pilot (exp/check/pilot_qwen38.md):

- ko/level1_listening.txt: the "Basic Dialogue / Response" type is split in two. "Response": the audio is ONLY the first line, the learner
  picks the reply, distractors answer a different kind of question. "Place": full dialogue, options are places. Reason: the old example
  ("가: 이름이 무엇입니까? 나: 저는 김철수입니다." + "알맞은 대답이나 장소를 고르십시오.") already contains the reply, and the models copy it
  (4 of 10 Qwen3.8 items; removing the reply afterwards left four fitting replies). The JSON example had two identical options (감사합니다); fixed.
- ko/level1_reading.txt: particle blank rules: blank right after the noun, exactly one grammatical option, the correct particle among the
  options, no 은/는 beside a case particle when both are grammatical. Reason: Qwen3.8 items with "아침에(____)", a missing correct particle,
  or two grammatical particles.

Added 2026-11-24 (second pass, from the failed Qwen3.8 pilot items):
- ja/level1_reading.txt: the "reading of the word" task needs a kanji stimulus; the old text allowed "simple kanji/hiragana", so 7 of 10
  items showed a word already in hiragana (はな, みず) and asked for its reading. Also fixed the typo "うに ある" -> "うえに ある". A first revision (run p1v) then gave single kanji (火, 食, 休) with
  several readings; the second asks for a 2-3 kanji word with one standard reading (run p1w).
- ko/level2_listening.txt: turns labelled A:/B: (the audio player of the app reads A and B in two voices and drops the labels; the en, ja
  and zh templates already use A:/B:, only the Korean ones used 가:/나:), and options name a speaker only by a name the dialogue gives
  (no 남자/여자: the player decides which voice A or B gets). The old example used 가:/나: in the dialogue but 남자/여자 in the options, so
  the models wrote options whose speaker cannot be identified from the audio. (A first revision used 남자:/여자: labels; corrected
  2026-11-24 after the user pointed out the A:/B: convention of the TTS.)
- ko/level1_listening.txt: also A:/B: labels instead of 가:/나:.
- NOTE for the original templates: loc/prompts/ko/level1_listening.txt and level2_listening.txt also use 가:/나: and would need A:/B: too.
- ko/level2_reading.txt: the blank replaces exactly the tested word (no part of the answer written next to it), exactly one grammatical
  option; notices/messages have no blank (3 of 10 items had an unused blank in a notice).
- ko/level3_*, level4_*: not changed. One passage with ( ㄱ ) for three questions is the intended TOPIK format; the empty blank in the
  sibling items is filled in the pipeline (validator.item_checks.fill_shared_blanks).
- zhs/ and zht/ level1-4_listening.txt (2026-11-24, user): speaker labels "说话者 A/B" and "說話者 A/B" replaced by "A：/B：" and a line telling
  the model to write only A：/B： (the app's audio player drops A:/B: labels and voices the two speakers; "说话者" would be read aloud).
  Words like 说话者态度 (the speaker's attitude) are not labels and stay.
