# damida - 2026-11-19 - new: automatic tests of the validator (rule checks v1/v2, reviewer prompt v2, level check). Run from the project folder:
#   ../.venv_genq/bin/python -m unittest tests.test_validator -v        (the lexical tests are skipped without ../.venv_lex)
#   ../.venv_lex/bin/python  -m unittest tests.test_validator -v
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from schemas.items_schemas import AssessmentItem, OptionChoice  # noqa: E402
from validator import evaluator  # noqa: E402
from validator.item_checks import check_item, strip_option_labels  # noqa: E402


def it(text, q, opts, key="A", sec="reading"):
    return {"text": text, "question": q, "options": [{"key": k, "content": c} for k, c in zip("ABCD", opts)],
            "correct_answer": key, "section": sec}


def codes(item, lang, level, v2=False):
    return [i.code for i in check_item(item, lang, level, v2=v2)]


def codes_v3(item, lang, level):
    return [i.code for i in check_item(item, lang, level, v3=True)]


class RuleChecks(unittest.TestCase):
    def test_truncated(self):
        self.assertIn("truncated_text", codes(it("The library opens at nine and closes at...", "When?", list("abcd")), "en", 2))

    def test_placeholder(self):
        self.assertIn("placeholder_text", codes(it("[INSERT PASSAGE HERE]", "What?", list("abcd")), "en", 2))

    def test_blank_missing(self):
        self.assertIn("blank_missing", codes(it("Tom goes to school every day.", "Which word best completes the sentence?", ["go", "goes", "going", "gone"]), "en", 2))
        self.assertIn("blank_missing", codes(it("Tom goes to school every day.", "Which word best completes the sentence?", ["go", "goes", "going", "gone"]), "en", 2, v2=True))

    def test_blank_present(self):
        self.assertEqual(codes(it("Tom ______ to school every day.", "Which word best completes the sentence?", ["go", "goes", "going", "gone"]), "en", 2), [])

    def test_complete_without_blank_v1_false_positive_v2_ok(self):
        item = it("The mayor's speech completes a long campaign. He thanked every volunteer and promised to open the new library next spring, adding that "
                  "the council would publish the budget in full before the vote.", "Which event does the speech complete?", ["a campaign", "a trial", "a season", "a tour"])
        self.assertIn("blank_missing", codes(item, "en", 3))            # v1 behaviour, kept for reproducing the earlier numbers
        self.assertNotIn("blank_missing", codes(item, "en", 3, v2=True))

    def test_question_in_text(self):
        self.assertIn("question_in_text", codes(it("What time does the supermarket close on Sunday?", "What time does the supermarket close on Sunday?", list("5678")), "en", 2))

    def test_person_mismatch(self):
        item = it("Mrs. Wang runs a bakery near the station and opens at six every morning, selling bread and cakes to people on their way to work for more than "
                  "twenty years now.", "Where does Mr. Wang work?", ["bakery", "school", "bank", "shop"])
        self.assertIn("person_not_in_text", codes(item, "en", 3))
        self.assertIn("person_not_in_text", codes(item, "en", 3, v2=True))

    def test_person_without_title_v2(self):
        item = it("佐藤さん、\n今週末は私の家でディナーをしましょう。\n7時に集まりましょう。\n田中より", "いつ、田中さんはディナーをしますか？", ["今週末", "来週", "今日", "明日"])
        self.assertIn("person_not_in_text", codes(item, "ja", 2))
        self.assertNotIn("person_not_in_text", codes(item, "ja", 2, v2=True))

    def test_synonymous_options(self):
        item = it("The road was closed because of snow, so we stayed home and watched films all weekend long without leaving the house even once during the storm.",
                  "Which word fits: ___ we stayed home.", ["Therefore", "Thus", "But", "And"])
        self.assertIn("synonymous_options", codes(item, "en", 3))

    def test_wrong_script(self):
        self.assertIn("wrong_script", codes(it("今天天气很好，我们去公园玩。", "他们去哪里？", ["公园", "学校", "商店", "医院"]), "zht", 2))
        self.assertEqual(codes(it("今天天氣很好，我們去公園玩。", "他們去哪裡？", ["公園", "學校", "商店", "醫院"]), "zht", 2), [])
        self.assertEqual(codes(it("今天天气很好，我们去公园玩。", "他们去哪里？", ["公园", "学校", "商店", "医院"]), "zhs", 2), [])

    def test_language_rules_are_off_by_default_and_hold_when_on(self):
        ko = it("자본주의적 생산 Relations에서 노동자의 자율성은 높다.", "무엇인가?", ["가", "나", "다", "라"])
        self.assertEqual([c for c in codes(ko, "ko", 3) if c.startswith("foreign")], [])
        on = [i for i in check_item(ko, "ko", 3, lang_rules=True)]
        self.assertIn("foreign_word", [i.code for i in on])
        self.assertTrue(all(i.severity == "hold" for i in on if i.code.startswith("foreign")))
        viet = it("노동자의 자율성이 hoạt된다.", "무엇인가?", ["가", "나", "다", "라"])
        self.assertIn("foreign_script", [i.code for i in check_item(viet, "ko", 3, lang_rules=True)])
        zh = it("[企業家在討論會上提到環保。", "他提到什麼？", ["環保", "學校", "商店", "公園"])
        self.assertIn("unbalanced_brackets", [i.code for i in check_item(zh, "zht", 3, lang_rules=True)])
        clean = it("今天天氣很好，我們去公園玩（星期六）。", "他們去哪裡？", ["公園", "學校", "商店", "醫院"])
        self.assertEqual([i.code for i in check_item(clean, "zht", 2, lang_rules=True)], [])
        self.assertEqual([i.code for i in check_item(it("Open 9 AM to 5 PM (TOEIC room).", "When?", ["9 AM", "5 PM", "7 AM", "noon"]), "en", 1, lang_rules=True)], [])

    def test_language_rules_2026_11_23(self):      # cases from the survey raters: ZH07, KO03, KO07
        def lr(item, lang, level=2):
            return [i.code for i in check_item(item, lang, level, "reading", lang_rules=True)]
        one_trad = it("我们去高雄的鹽埕区吃饭。", "他们去哪里？", ["高雄", "台北", "台中", "台南"])
        self.assertIn("wrong_script_single", lr(one_trad, "zhs"))
        self.assertNotIn("wrong_script_single", [i.code for i in check_item(one_trad, "zhs", 2, "reading")])   # off without the flag
        self.assertNotIn("wrong_script_single", lr(it("我们去公园玩。", "他们去哪里？", ["公园", "学校", "商店", "医院"]), "zhs"))
        dbl = it("학교에(________) 가요.", "( )에 들어갈 가장 알맞은 것을 고르십시오.", ["이", "을", "에", "은"])
        self.assertIn("blank_after_particle", lr(dbl, "ko", 1))
        ok = it("학교(________) 가요.", "( )에 들어갈 가장 알맞은 것을 고르십시오.", ["이", "을", "에", "은"])
        self.assertNotIn("blank_after_particle", lr(ok, "ko", 1))
        noun_ends_in_i = it("아이(____) 웃어요.", "빈칸에 알맞은 말은?", ["가", "를", "에", "은"])
        self.assertNotIn("blank_after_particle", lr(noun_ends_in_i, "ko", 1))
        conn = it("회사는 원격 근무를 늘렸다. ( ㄱ ) 따라서, 직원들의 의견을 들어야 한다.", "( ㄱ )에 들어갈 접속어를 고르십시오.", ["뿐만 아니라", "이유는", "그러나", "따라서"])
        self.assertIn("option_next_to_blank", lr(conn, "ko", 3))
        conn_ok = it("회사는 원격 근무를 늘렸다. ( ㄱ ) 직원들은 불편하다고 말한다.", "( ㄱ )에 들어갈 접속어를 고르십시오.", ["뿐만 아니라", "이유는", "그러나", "따라서"])
        self.assertNotIn("option_next_to_blank", lr(conn_ok, "ko", 3))
        zh_opts = it("국제 정치 상황이 복잡해지고 있다.", "알맞은 것을 고르십시오.", ["国际合作是唯一途径。", "过去更加稳定。", "冲突在增加。", "经济差距加剧。"])
        self.assertIn("foreign_option", lr(zh_opts, "ko", 4))
        self.assertNotIn("foreign_option", lr(it("한국의 수도는 서울(首都)이다.", "수도는?", ["서울", "부산", "대구", "인천"]), "ko", 1))
        labels = it("我想买东西。", "他要去哪里？", ["A 商店", "(B) 学校", "C. (C) 医院", "D 饭馆"])
        self.assertEqual(strip_option_labels(labels), 4)
        self.assertEqual([o["content"] for o in labels["options"]], ["商店", "学校", "医院", "饭馆"])
        en = it("I want to buy food.", "Where?", ["A shop", "A school", "A hospital", "A bank"])
        self.assertEqual(strip_option_labels(en), 0)          # "A shop" as option A: a word, not a label (no CJK after it)
        self.assertEqual(en["options"][0]["content"], "A shop")

    def test_korean_particle(self):
        self.assertIn("particle_mismatch", codes(it("출구(____) 있습니다.", "빈칸에 알맞은 말은?", ["이", "가", "을", "를"]), "ko", 2))
        self.assertEqual(codes(it("출구(____) 있습니다.", "빈칸에 알맞은 말은?", ["가", "이", "을", "를"]), "ko", 2), [])

    def test_short_l3_reading(self):
        self.assertIn("text_too_short", codes(it("It rains.", "Why?", list("abcd")), "en", 3))

    def test_key_and_duplicates(self):
        self.assertIn("key_not_an_option", codes(it("Tom is here.", "Who is here?", ["Tom", "Ann", "Bob", "Sue"], "E"), "en", 2))
        self.assertIn("duplicate_or_empty_option", codes(it("Tom is here.", "Who is here?", ["Tom", "Tom", "Bob", "Sue"]), "en", 2))


class ScriptWordLevel(unittest.TestCase):      # 2026-11-26: word-level Simplified/Traditional check (script_hits); the cases the per-character lists let through
    def lr(self, item, lang, level=3):
        return [i.code for i in check_item(item, lang, level, "reading", lang_rules=True)]

    def test_missed_before(self):       # all banked or valid in Rounds 2-4
        zht = it("透過數據分析來進行精准識別和預測。", "主要優點是什麼？", ["速度", "準確", "價格", "安全"])
        self.assertIn("wrong_script_word", self.lr(zht, "zht"))
        self.assertIn("wrong_script_single", self.lr(it("我们去高雄的鹽埕区吃饭。", "他们去哪里？", ["高雄", "台北", "台中", "台南"]), "zhs", 2))
        zhs = it("我们应立足於技术本体论。", "他主张什么？", ["技术", "伦理", "法律", "经济"])
        self.assertIn("wrong_script_single", self.lr(zhs, "zhs", 4))
        jp = it("他喜歡讀書。", "他喜歡什麼？", ["読書", "運動", "音樂", "電影"])
        self.assertIn("japanese_kanji", self.lr(jp, "zht", 2))
        self.assertIn("wrong_script_word", self.lr(it("今天我們去哪里？", "去哪裡？", ["公園", "學校", "商店", "醫院"]), "zht", 1))
        self.assertIn("wrong_script_word", self.lr(it("然后我們去了公園。", "後來去哪裡？", ["公園", "學校", "商店", "醫院"]), "zht", 1))

    def test_right_words_pass(self):    # right in Traditional (Taiwan) although the converter rewrites or the character also exists in Simplified
        ok = it("我們搭了三公里的路，干預了皇后的決定，了解後批准，在台北喝茶，一系列的占據與獨占，托運行李，夥伴和烏托邦。",
                "他們做了什麼？", ["公園", "學校", "商店", "醫院"])
        self.assertEqual([c for c in self.lr(ok, "zht") if c.startswith(("wrong_script", "japanese"))], [])
        okc = it("著名的作家寫了乾坤與瞭望。", "什麼？", ["書", "畫", "歌", "戲"])
        self.assertEqual([c for c in self.lr(it("这位著名作家写了乾坤和瞭望。", "什么？", ["书", "画", "歌", "戏"]), "zhs")
                          if c.startswith(("wrong_script", "japanese"))], [])
        self.assertEqual([c for c in self.lr(okc, "zht") if c.startswith(("wrong_script", "japanese"))], [])

    def test_script_hits_direct(self):
        from validator.item_checks import script_hits
        self.assertEqual(script_hits("伙伴 雇主 凶殘 晒衣服 划船 咨詢 游泳 公里 皇后 一系列", "zht"), {"certain": [], "ambiguous": [], "japanese": []})
        self.assertEqual(script_hits("精准", "zht")["ambiguous"], ["准"])
        self.assertEqual(script_hits("风筝", "zht")["certain"], ["风", "筝"])
        self.assertEqual(script_hits("看著孩子，鹽埕", "zhs")["certain"], ["鹽"])

    def test_off_without_flag(self):
        plain = it("透過數據分析來進行精准識別。", "什麼？", ["速度", "準確", "價格", "安全"])
        self.assertNotIn("wrong_script_word", [i.code for i in check_item(plain, "zht", 3, "reading")])


class LexicalLevel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from validator import level_check
        cls.lc = level_check
        if not level_check.available():
            raise unittest.SkipTest("tokenizer packages (../.venv_lex) are not installed")

    def test_sentences_are_decided(self):      # the old code gate says partly_unknown for every one of these
        for lang, lv, text in [("en", 2, "Tom goes to school every day."), ("ja", 2, "私は毎日学校に行きます。"),
                               ("ko", 2, "저는 매일 학교에 갑니다."), ("zhs", 2, "我每天去学校学习汉语。")]:
            f = self.lc.level_facts({"text": text, "question": "", "options": []}, lang, lv)
            self.assertGreaterEqual(f["listed"], 3, (lang, text))

    def test_l4_too_easy_is_held_only_in_v2(self):
        easy = it("Tom goes to school every day. He likes his teacher and his friends. After school he plays football in the park and then goes home to eat dinner "
                  "with his mother and father.", "Where does Tom go after school?", ["the park", "the shop", "the bank", "the lake"])
        self.assertNotIn("lexical_too_easy", codes(easy, "en", 4))
        self.assertIn("lexical_too_easy", codes(easy, "en", 4, v2=True))

    def test_l4_rich_text_is_not_held(self):
        rich = it("The ubiquitous nature of digital surveillance has profoundly reshaped contemporary notions of privacy, compelling legislators to reconsider "
                  "longstanding regulatory frameworks and prompting scholars to scrutinise the ethical ramifications of pervasive data collection.",
                  "What has the nature of surveillance reshaped?", ["notions of privacy", "tax law", "trade routes", "farming"])
        self.assertNotIn("lexical_too_easy", codes(rich, "en", 4, v2=True))


class LevelModelV3(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from validator import level_check, level_model
        cls.lm = level_model
        if not level_check.available():
            raise unittest.SkipTest("tokenizer packages (../.venv_lex) are not installed")

    def test_probability_is_a_probability(self):
        item = it("Tom goes to school every day. He likes his teacher.", "Where does Tom go?", ["school", "park", "shop", "lake"])
        for lang, lv in (("en", 3), ("en", 4)):
            p = self.lm.p_agree(item, lang, lv)
            self.assertTrue(0.0 <= p <= 1.0)

    def test_short_easy_l4_item_is_held_in_v3_only(self):
        easy = it("Tom goes to school.", "Where does Tom go?", ["school", "park", "shop", "lake"])
        self.assertIn("level_model_hold", codes_v3(easy, "en", 4))
        self.assertNotIn("level_model_hold", codes(easy, "en", 4, v2=True))

    def test_l1_l2_items_are_never_held_by_the_model(self):
        easy = it("Tom goes to school.", "Where does Tom go?", ["school", "park", "shop", "lake"])
        self.assertNotIn("level_model_hold", codes_v3(easy, "en", 2))

    def test_threshold_and_training_note(self):
        m = self.lm.model()
        self.assertTrue(0.0 < m["tau"] < 1.0)
        self.assertIn("v3", m["trained_on"])


class BlindLevel(unittest.TestCase):
    class Fake:
        def __init__(self, reply):
            self.reply, self.prompt = reply, None

        def generate_json(self, prompt, system_prompt=None, **kw):
            self.prompt = prompt
            return self.reply

    def item(self):
        return AssessmentItem(id="1", section="reading", text="Supermarket Notice: Open every day from 9:00 AM to 9:00 PM.", question="When does it open?",
                              options=[OptionChoice(key=k, content=c) for k, c in zip("ABCD", ["9 AM", "5 PM", "7 AM", "noon"])], correct_answer="A")

    def test_prompt_does_not_name_a_claimed_level(self):
        fake = self.Fake({"level": 2, "reason": "short notice"})
        self.assertEqual(evaluator.predict_level_blind(fake, self.item(), "en"), 2)
        self.assertNotIn("Target level", fake.prompt)
        self.assertNotIn("{", fake.prompt.replace('{"level"', "").replace("<1|2|3|4>", ""))     # no unfilled placeholder

    def test_unusable_reply_is_none(self):
        self.assertIsNone(evaluator.predict_level_blind(self.Fake({"level": 9}), self.item(), "en"))
        self.assertIsNone(evaluator.predict_level_blind(self.Fake("nonsense"), self.item(), "en"))


class ReviewerPromptV2(unittest.TestCase):
    class Fake:
        def __init__(self, reply):
            self.reply, self.prompt = reply, None

        def generate_json(self, prompt, system_prompt=None, **kw):
            self.prompt = prompt
            return self.reply

    def item(self):
        return AssessmentItem(id="1", section="reading", text="Supermarket Notice: Open every day from 9:00 AM to 9:00 PM.", question="When does it open?",
                              options=[OptionChoice(key=k, content=c) for k, c in zip("ABCD", ["9 AM", "5 PM", "7 AM", "noon"])], correct_answer="A")

    def run_review(self, reply, level=2):
        fake = self.Fake(reply)
        text = (Path(evaluator.PROMPTS_DIR) / "evaluate_item_v2.txt").read_text(encoding="utf-8")
        out = evaluator.evaluate_item(fake, self.item(), "en", level, level_label="Level 2 (CEFR A1-A2)", prompt_text=text)
        return fake.prompt, out

    def test_prompt_is_filled_in(self):
        prompt, _ = self.run_review({"my_answer": "A", "my_level": 2, "verdict": "accept", "reason": "ok", "feedback": ""})
        for placeholder in ("{level_spec_full}", "{all_level_specs}", "{level_spec}", "{stimulus}", "{options}", "{language}"):
            self.assertNotIn(placeholder, prompt)
        self.assertIn("LEVEL 4:", prompt)

    def test_matching_level_is_banked(self):
        _, out = self.run_review({"my_answer": "A", "my_level": 2, "verdict": "accept", "reason": "ok", "feedback": ""})
        self.assertEqual((out["verdict"], out["needs_review"], out["my_level"]), ("accept", False, 2))

    def test_level_mismatch_is_held_not_rejected(self):
        _, out = self.run_review({"my_answer": "A", "my_level": 1, "verdict": "accept", "reason": "ok", "feedback": ""})
        self.assertEqual(out["verdict"], "accept")
        self.assertTrue(out["needs_review"])
        self.assertIn("reviewer_level_mismatch", out["review_reasons"])

    def test_wrong_own_answer_is_rejected(self):
        _, out = self.run_review({"my_answer": "B", "my_level": 2, "verdict": "accept", "reason": "ok", "feedback": ""})
        self.assertEqual(out["verdict"], "reject")


class LanguageJudgeParts(unittest.TestCase):      # no API call: prompt and reply parsing only
    def test_prompt_and_parse(self):
        from validator.language_judge import build_prompt, parse
        item = it("我们去高雄。", "他们去哪里？", ["高雄", "台北", "台中", "台南"])
        p = build_prompt(item, "zhs")
        self.assertIn("Simplified Chinese characters only", p)
        self.assertNotIn("The correct option is", p)          # the strict prompt used as the gate does not see the key
        self.assertIn("The correct option is A", build_prompt(item, "zhs", "key-aware"))
        self.assertEqual(parse('x {"language_ok": false, "major": [{"type": "b"}]} y')["language_ok"], False)
        self.assertFalse(parse("no json")["parse_ok"])


class SharedBlank(unittest.TestCase):      # 2026-11-24: Korean L3/L4 question sets share one passage with ( ㄱ )
    def test_fill_for_siblings_only(self):
        from validator.item_checks import fill_shared_blanks
        text = "도시 공간이 바뀌고 있다. ( ㄱ ) 따라서 사회적 자본이 중요하다."
        a = it(text, "이 글의 중심 생각으로 가장 알맞은 것을 고르십시오.", ["가", "나", "다", "라"])
        b = it(text, "( ㄱ )에 들어갈 가장 알맞은 표현을 고르십시오.", ["(A) 공공 공간이 줄면서", "B", "C", "D"], key="A")
        c = it(text, "글의 내용과 같은 것을 고르십시오.", ["가", "나", "다", "라"])
        self.assertEqual(fill_shared_blanks([a, b, c]), 2)
        self.assertEqual(a["text"], "도시 공간이 바뀌고 있다. 공공 공간이 줄면서 따라서 사회적 자본이 중요하다.")
        self.assertEqual(c["text"], a["text"])
        self.assertIn("( ㄱ )", b["text"])                       # the item that asks about the blank keeps it
        self.assertNotIn("unused_blank", codes(a, "ko", 3))

    def test_key_already_next_to_blank_is_not_doubled(self):
        from validator.item_checks import fill_shared_blanks
        text = "녹지가 줄고 있다. 따라서 ( ㄱ ) 자연을 도시에 통합해야 한다."
        a = it(text, "강연의 핵심 논지를 고르십시오.", ["가", "나", "다", "라"])
        b = it(text, "( ㄱ )에 들어갈 말을 고르십시오.", ["그러나", "따라서", "게다가", "반면"], key="B")
        self.assertEqual(fill_shared_blanks([a, b]), 1)
        self.assertEqual(a["text"], "녹지가 줄고 있다. 따라서 자연을 도시에 통합해야 한다.")

    def test_no_asker_or_single_item_is_left_alone(self):
        from validator.item_checks import fill_shared_blanks
        text = "도시 공간이 바뀌고 있다. ( ㄱ ) 따라서 사회적 자본이 중요하다."
        a = it(text, "이 글의 중심 생각으로 가장 알맞은 것을 고르십시오.", ["가", "나", "다", "라"])
        c = it(text, "글의 내용과 같은 것을 고르십시오.", ["가", "나", "다", "라"])
        self.assertEqual(fill_shared_blanks([a, c]), 0)
        self.assertEqual(fill_shared_blanks([it(text, "( ㄱ )에 들어갈 표현은?", ["가", "나", "다", "라"])]), 0)


class SolverV2(unittest.TestCase):      # 2026-11-24: evidence quote and always-major list
    def test_evidence(self):
        from validator.solver import decide
        item = it("가: 민수 씨는 내일 시험이 있어서 바빠요.", "대화의 내용과 같은 것을 고르십시오.", ["민수 씨는 내일 바쁩니다.", "b", "c", "d"], key="A")
        ok = {"options": [{"key": "A", "status": "correct"}], "answerable": True, "problems": [], "evidence": "내일 시험이 있어서 바빠요"}
        self.assertEqual(decide(ok, "A", item)["solver_verdict"], "pass")
        bad = dict(ok, evidence="민수 씨는 모레 여행을 가요")
        self.assertEqual(decide(bad, "A", item)["solver_verdict"], "hold")
        self.assertEqual(decide(dict(ok, evidence=""), "A", item)["solver_verdict"], "hold")
        self.assertEqual(decide(dict(ok, evidence=""), "A")["solver_verdict"], "pass")          # v1: no evidence check
        blank = it("커피(________) 마셔요.", "( )에 들어갈 가장 알맞은 것을 고르십시오.", ["를", "을", "이", "에"], key="A")
        self.assertEqual(decide(dict(ok, evidence=""), "A", blank)["solver_verdict"], "pass")   # form item: no evidence needed

    def test_prompt(self):
        from validator.solver import build_prompt
        item = it("text", "q", ["a", "b", "c", "d"])
        self.assertIn("ALWAYS major", build_prompt(item, "en", v2=True))
        self.assertNotIn("ALWAYS major", build_prompt(item, "en"))


class SpeakerLabels(unittest.TestCase):      # 2026-11-24: the app's audio player reads A:/B: labels only
    def test_zh_and_ko(self):
        from validator.item_checks import normalize_speaker_labels
        zs = it("说话者 A：请问几点开会？说话者 B：下午两点。", "说话者 B 说了什么？", ["a", "b", "c", "d"], sec="listening")
        self.assertEqual(normalize_speaker_labels(zs, "zhs"), 2)
        self.assertEqual(zs["text"], "A：请问几点开会？B：下午两点。")
        self.assertEqual(zs["question"], "说话者 B 说了什么？")                      # the question keeps its words
        zt = it("說話者A：你好。說話者 B:你好！", "q", ["a", "b", "c", "d"], sec="listening")
        self.assertEqual(normalize_speaker_labels(zt, "zht"), 2)
        self.assertEqual(zt["text"], "A：你好。B：你好！")
        ko = it("가: 이름이 뭐예요? 나: 민수예요.", "q", ["a", "b", "c", "d"], sec="listening")
        self.assertEqual(normalize_speaker_labels(ko, "ko"), 2)
        self.assertEqual(ko["text"], "A: 이름이 뭐예요? B: 민수예요.")
        one = it("가: 학교", "q", ["a", "b", "c", "d"], sec="listening")
        self.assertEqual(normalize_speaker_labels(one, "ko"), 0)
        att = it("说话者态度很好。", "q", ["a", "b", "c", "d"], sec="listening")
        self.assertEqual(normalize_speaker_labels(att, "zhs"), 0)


class FixScript(unittest.TestCase):          # 2026-11-26: a mixed-script item is rewritten into the requested script
    def test_zht_and_zhs(self):
        try:
            import opencc  # noqa: F401
        except ImportError:
            self.skipTest("opencc not installed")
        from validator.item_checks import fix_script
        zt = {"text": "阅读短文：我和小華去公園玩。", "question": "他們去哪裡？", "options": [{"key": "A", "content": "公园"}, {"key": "B", "content": "學校"}]}
        self.assertEqual(fix_script(zt, "zht"), 2)
        self.assertEqual(zt["text"], "閱讀短文：我和小華去公園玩。")
        self.assertEqual(zt["options"][0]["content"], "公園")
        right = {"text": "台北的群眾吃飯。", "question": "誰？", "options": []}
        self.assertEqual(fix_script(right, "zht"), 0)     # right-script variants stay
        self.assertEqual(right["text"], "台北的群眾吃飯。")
        zs = {"text": "我們去公園。", "question": "他们去哪里？", "options": []}
        self.assertEqual(fix_script(zs, "zhs"), 1)
        self.assertEqual(fix_script(zs, "en"), 0)


class WrongWord(unittest.TestCase):          # 2026-11-26: a Traditional word that is a wrong conversion (幹預 for 干預)
    def test_wrong_word(self):
        try:
            import opencc  # noqa: F401
        except ImportError:
            self.skipTest("opencc not installed")
        from validator.item_checks import wrong_words
        self.assertEqual(wrong_words("取消市場幹預機制"), ["幹>干"])
        self.assertEqual(wrong_words("標准答案"), ["准>準"])
        for ok in ("干預", "幹部很忙", "幹活", "乾淨", "頭髮很長", "這裏很好", "台灣", "麵包"):
            self.assertEqual(wrong_words(ok), [], ok)


class Spanish(unittest.TestCase):          # Spanish (lang "es"): word list ELELex, rule checks, language rules, lexical check
    PASSAGE = ("La biblioteca municipal abre de lunes a viernes a las nueve de la mañana y cierra a las ocho de la tarde. Los sábados solo abre por la "
               "mañana y los domingos permanece cerrada. Para sacar libros hace falta un carné, que es gratuito para los vecinos del barrio.")

    def lcodes(self, item, level=2):
        return [i.code for i in check_item(item, "es", level, lang_rules=True)]

    def test_clean_items(self):
        blank = it("María ( ) en la casa.", "Elige la palabra que completa la oración.", ["está", "estamos", "están", "estoy"])
        self.assertEqual(codes(blank, "es", 1), [])
        self.assertEqual(self.lcodes(blank, 1), [])
        # the layout of the L1/L2 sentence-completion task (templates changed 2026-12-17): the sentence with the blank is the stimulus, the question is fixed
        new_es = it("Voy ( ) la estación de tren.", "Elige la opción que completa correctamente la oración.", ["a", "en", "de", "con"])
        new_en = it("I have ( ) orange in my bag.", "Choose the option that correctly completes the sentence.", ["an", "a", "the", "some"])
        for level in (1, 2):
            for v2 in (False, True):
                self.assertEqual(codes(new_es, "es", level, v2=v2), [])
                self.assertEqual(codes(new_en, "en", level, v2=v2), [])
            self.assertEqual(self.lcodes(new_es, level), [])
        # the old layout (stimulus = the instruction, blank only in the question) is still rejected
        self.assertIn("blank_missing", codes(it("Complete the sentence with the correct grammatical form.", "María ( ) en la casa.", ["está", "estamos", "están", "estoy"]), "es", 1))
        reading = it(self.PASSAGE, "¿A qué hora cierra la biblioteca los viernes?", ["A las ocho de la tarde", "A las nueve de la mañana", "Al mediodía", "No abre"])
        self.assertEqual(codes(reading, "es", 3), [])
        self.assertEqual(self.lcodes(reading, 3), [])       # á é í ó ú ñ ¿ are Spanish, not a foreign script

    def test_blank_missing(self):
        item = it("María está en la casa.", "¿Qué palabra completa la oración?", ["está", "estamos", "están", "estoy"])
        self.assertIn("blank_missing", codes(item, "es", 2))
        self.assertNotIn("blank_missing", codes(it("María ( ) en la casa.", "¿Qué palabra completa la oración?", ["está", "estamos", "están", "estoy"]), "es", 2))
        # the Spanish verb form "complete" is not the English word of the v1 pattern
        self.assertNotIn("blank_missing", codes(it(self.PASSAGE, "¿Qué debe hacer el vecino para que su solicitud se complete?", list("abcd")), "es", 3))

    def test_text_too_short_counts_words(self):
        self.assertIn("text_too_short", codes(it("La biblioteca abre a las nueve y cierra a las ocho.", "¿Cuándo abre?", list("abcd")), "es", 3))
        self.assertNotIn("text_too_short", codes(it(self.PASSAGE, "¿Cuándo abre?", list("abcd")), "es", 3))

    def test_person(self):
        text = self.PASSAGE + " El señor García trabaja allí desde hace veinte años."
        self.assertNotIn("person_not_in_text", codes(it(text, "¿Desde cuándo trabaja el Sr. García en la biblioteca?", list("abcd")), "es", 3))
        self.assertIn("person_not_in_text", codes(it(text, "¿Desde cuándo trabaja la señora Morales en la biblioteca?", list("abcd")), "es", 3))

    def test_synonymous_options(self):
        item = it("Llovía mucho; ( ), salimos a pasear.", "¿Qué conector completa la oración?", ["sin embargo", "no obstante", "porque", "cuando"])
        self.assertIn("synonymous_options", codes(item, "es", 3))

    def test_language_rules(self):
        self.assertIn("foreign_script", self.lcodes(it("Mi amigo François vive en Madrid.", "¿Dónde vive?", ["En Madrid", "En París", "En Roma", "En Lima"])))
        self.assertIn("foreign_script", self.lcodes(it("Me gusta el 寿司 de este restaurante.", "¿Qué le gusta?", list("abcd"))))
        self.assertIn("inverted_punctuation", self.lcodes(it("Hola, Carlos. Qué tal estás?", "¿Cómo saluda?", list("abcd"))))
        self.assertIn("inverted_punctuation", self.lcodes(it("Hola, Carlos.", "Cómo saluda la mujer?", list("abcd"))))
        self.assertNotIn("inverted_punctuation", self.lcodes(it("¡Hola, Carlos! ¿Qué tal estás?", "¿Cómo saluda la mujer?", ["¡Hola!", "Adiós", "Gracias", "Perdón"])))

    def test_word_list(self):
        from validator import vocab
        if not vocab.available("es"):
            self.skipTest("data/vocab/es.csv not installed (tools/fetch_vocab.py es)")
        self.assertEqual(vocab.check_text("Manzana", "es", 1)["status"], "in_level")
        self.assertEqual(vocab.check_text("casas", "es", 1)["status"], "in_level")           # plural -> lemma
        self.assertEqual(vocab.check_text("roja", "es", 1)["status"], "in_level")            # feminine -> lemma
        self.assertEqual(vocab.check_text("paradigma", "es", 1)["status"], "above_level")
        self.assertEqual(vocab.check_text("casa", "es", 4)["status"], "below_level")
        self.assertEqual(vocab.check_text("plontaro", "es", 1)["status"], "not_found")
        self.assertEqual(vocab.check_text("¿Dónde está la casa?", "es", 1)["unknown"], ["está"])   # ¿ ? are not part of a token; verb forms are not lemmatized here

    def test_lexical_level(self):
        from validator import level_check
        if not level_check.available("es"):
            self.skipTest("spacy with es_core_news_sm, or data/vocab/es.csv, not installed")
        easy = it("Me llamo Ana y vivo en una casa grande con mi familia. Tengo un perro y dos gatos. Todos los días voy a la escuela con mi hermano y por la "
                  "tarde como en casa con mis padres. Me gusta leer libros y jugar con mis amigos en el parque.", "¿Con quién vive Ana?", list("abcd"))
        f = level_check.level_facts(easy, "es", 4)
        self.assertGreater(f["coverage"], 0.8)
        self.assertLess(f["reach"], 0.20)
        self.assertEqual(f["bands"][4], 0)
        # the facts are there for analysis, but the L4 hold and the level model are not applied to Spanish (not calibrated for the Spanish list)
        self.assertNotIn("lexical_too_easy", codes(easy, "es", 4, v2=True))
        self.assertNotIn("level_model_hold", codes_v3(easy, "es", 4))


if __name__ == "__main__":
    unittest.main()
