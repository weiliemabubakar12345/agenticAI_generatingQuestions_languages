# 2026-12-02: anonymised ratings of Survey 5 for data_release/survey5_ratings.jsonl (no timestamps, no profiles, no free-text comments).
import sys, json
from pathlib import Path
sys.path.insert(0, 'tools'); sys.argv = [sys.argv[0], '.', '../paper_r5/survey5/PRIVATE_responses_20261202.xlsx', '/dev/null']
import io, contextlib
with contextlib.redirect_stdout(io.StringIO()):
    exec(open('tools/score_survey_round5_followup.py').read())
out = []
for s, rs in used.items():
    for n, x in enumerate(rs, 1):
        for iid, rt in x['ratings'].items():
            k = key5[iid]; o = norm5(rt, k)
            d = dict(survey_item=iid, set=s, part=k['part'], rater=n, run=k['run'], template=k['template'], idx=k['idx'], model=k['model'],
                     group=k['group'], claimed_level=k['claimed_level'], key_shown=k['key_shown'], distractors=o['q4'], facts=o['q5'])
            if k['part'] == 'A':
                d.update(rater_answer=o['answer'], rater_exactly_one_correct=o['one'], rater_level=o['rlevel'], human_content_valid=o['content_valid'],
                         human_valid=o['valid'], judge_content_valid=S.judge_content(k))
            else:
                d['survey4_item'] = k['survey4_item']
            out.append(d)
Path('data_release/survey5_ratings.jsonl').write_text('\n'.join(json.dumps(d, ensure_ascii=False) for d in sorted(out, key=lambda d: (d['set'], d['survey_item'], d['rater']))) + '\n', encoding='utf-8')
print(len(out))
