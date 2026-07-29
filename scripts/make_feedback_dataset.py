"""
Build a domain-matched, labeled employee-feedback dataset for fine-tuning the
NexaHR sentiment model.

Labels follow the same two-class scheme the app already uses downstream:
    0 -> NEGATIVE  (distress / needs attention)
    1 -> POSITIVE  (stable / healthy)

The generator deliberately includes "hard" cases that a generic movie-review
sentiment model (distilbert-...-sst-2) tends to get wrong:
  * STABLE feedback that contains negative-sounding words
    ("deadlines were brutal but I love the challenge")
  * DISTRESS feedback phrased calmly or sarcastically
    ("I'm fine, totally sustainable, sure")
These force the model to learn workplace-wellbeing meaning, not surface polarity.

Output: feedback_dataset.csv  (columns: text, label, split)
"""
import csv
import random

random.seed(42)

# ── building blocks ────────────────────────────────────────────────────────
roles      = ["", "Honestly, ", "To be frank, ", "Lately, ", "These days, ",
              "This quarter, ", "Right now, ", "If I'm honest, "]
teams      = ["the team", "my squad", "our department", "the group", "my project"]
managers   = ["my manager", "my lead", "leadership", "my supervisor"]

# DISTRESS — explicit
distress_explicit = [
    "I'm completely burned out and running on empty.",
    "I haven't slept properly in weeks because of work stress.",
    "The deadlines are impossible and I feel totally unsupported.",
    "I'm exhausted, anxious, and seriously thinking about quitting.",
    "The workload is crushing me and nobody seems to notice.",
    "Every morning I feel dread before I even open my laptop.",
    "I'm overwhelmed and I can't switch off, even on weekends.",
    "I feel invisible here; my concerns are constantly ignored.",
    "I'm stretched way too thin and it's affecting my health.",
    "The pressure is relentless and I've lost all motivation.",
    "I cry before meetings now and I don't know how much longer I can do this.",
    "There's no work-life balance left; work has taken over everything.",
    "I feel like I'm drowning and there's no support from above.",
    "Constant overtime is wrecking my mental health.",
    "I dread Mondays and feel numb by Wednesday.",
]

# DISTRESS — understated / sarcastic (HARD: sounds calm or even positive)
distress_subtle = [
    "I'm fine. Everything's totally sustainable. Sure.",
    "I'm coping, but I'm completely running on empty.",
    "Managing, I guess, just permanently exhausted.",
    "It's great, if you enjoy never sleeping.",
    "All good here, assuming burnout counts as good.",
    "Still hanging in there, barely, but hanging.",
    "Oh it's wonderful, I only work every single weekend.",
    "I'm okay, just quietly falling apart, no big deal.",
    "Everything is perfectly under control, said no one ever.",
    "Sure, I'm thriving, if thriving means crying in the car.",
    "Doing my best, though 'best' now means surviving.",
    "Totally manageable, if you ignore the constant anxiety.",
    "Loving the chaos, in the way you love a slow-motion crash.",
    "I'm functional, technically, on caffeine and fumes.",
]

# STABLE — explicit
stable_explicit = [
    "I'm really thriving here and feel genuinely supported.",
    "Great balance lately; my manager is incredibly supportive.",
    "Work is going well and I feel energized most days.",
    "I love my team and the projects keep me engaged.",
    "Feeling motivated, rested, and happy with my workload.",
    "The flexible schedule gives me plenty of room to breathe.",
    "I feel valued and my growth is genuinely encouraged.",
    "Solid week; deadlines were realistic and well planned.",
    "I'm in a good place, calm and confident about my work.",
    "My workload is healthy and leadership communicates clearly.",
    "Happy here; the culture is supportive and respectful.",
    "I feel trusted to do my best work without micromanagement.",
    "Good momentum, good people, and I actually enjoy Mondays.",
    "Well rested and excited about what we're building.",
    "Everything feels sustainable and I'm genuinely content.",
]

# STABLE — tricky positives (HARD: negative-sounding words, positive meaning)
stable_subtle = [
    "The deadlines were brutal but I genuinely love the challenge.",
    "Tough quarter, yet I feel energized and well supported.",
    "It was a hard sprint, but the team carried each other and we shipped it.",
    "Stressful launch, honestly, but rewarding and I'd do it again.",
    "Crazy busy week, but in the best way; I'm thriving on it.",
    "Heavy workload lately, though I feel motivated, not drained.",
    "The problem was painful to solve, but cracking it felt amazing.",
    "Demanding role, sure, but I've never felt more capable.",
    "Exhausting in a good way; I finished proud and energized.",
    "Chaotic project, but my manager had my back the whole time.",
    "Rough start to the quarter, but it turned into my best one yet.",
    "Intense deadlines, but the support made it totally doable.",
    "It was overwhelming at first, then it clicked and I loved it.",
    "Brutal timeline, great outcome, and I'd happily do it again.",
]

def augment(sentences):
    """Add light prefixes / context to multiply variety."""
    out = set()
    for s in sentences:
        out.add(s)
        for _ in range(6):
            pre = random.choice(roles)
            t = random.choice(teams)
            m = random.choice(managers)
            variant = s.replace("the team", t).replace("my manager", m)
            out.add((pre + variant[0].lower() + variant[1:]) if pre else variant)
    return list(out)

# ── GROUPED split: hold out whole SEED sentences BEFORE augmenting ───────────
# Earlier this split augmented rows AFTER expansion, so prefixed / synonym-swapped
# variants of the same seed ("burned out..." vs "Honestly, burned out...") landed on
# both sides — near-duplicate leakage that inflated test accuracy to ~100%. Splitting
# the *seeds* first, then augmenting each side separately, guarantees the test set is
# genuinely unseen wording and yields an honest (lower) score.
def split_seeds(seeds, frac=0.8):
    seeds = list(seeds)
    random.shuffle(seeds)
    cut = max(1, round(len(seeds) * frac))
    return seeds[:cut], seeds[cut:]

# normalize a sentence to its seed "core" (undo augment's prefixes + synonym swaps)
# so the leakage guard below can catch near-duplicates, not just exact matches.
def core(t):
    t = t.strip()
    for pre in roles:
        if pre and t.startswith(pre):
            t = t[len(pre):]
            t = t[0].upper() + t[1:] if t else t
            break
    low = t.lower()
    for syn in teams + managers:
        low = low.replace(syn, "X")
    return low

train_rows, test_rows = [], []
for grp, label in [(distress_explicit, 0), (distress_subtle, 0),
                   (stable_explicit, 1), (stable_subtle, 1)]:
    tr_seeds, te_seeds = split_seeds(grp, 0.8)          # <- split seeds, not variants
    for text in augment(tr_seeds):
        train_rows.append((text, label))
    for text in augment(te_seeds):
        test_rows.append((text, label))

# dedupe exact strings within each split
def dedupe(rows):
    seen, out = set(), []
    for t, l in rows:
        if t not in seen:
            seen.add(t); out.append((t, l))
    return out
train_rows, test_rows = dedupe(train_rows), dedupe(test_rows)

# leakage guard: drop any test row whose seed-core also appears in train
train_cores = {core(t) for t, _ in train_rows}
before = len(test_rows)
test_rows = [(t, l) for t, l in test_rows if core(t) not in train_cores]
dropped = before - len(test_rows)
if dropped:
    print(f"Leakage guard: dropped {dropped} test row(s) overlapping train.")

# balance each split independently to equal class counts
def balance(rows):
    neg = [r for r in rows if r[1] == 0]
    pos = [r for r in rows if r[1] == 1]
    n = min(len(neg), len(pos))
    out = neg[:n] + pos[:n]
    random.shuffle(out)
    return out
train = balance(train_rows)
test  = balance(test_rows)

with open("data/feedback_dataset.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["text", "label", "split"])
    for t, l in train:
        w.writerow([t, l, "train"])
    for t, l in test:
        w.writerow([t, l, "test"])

print(f"Total: {len(train)+len(test)}  | train: {len(train)}  test: {len(test)}")
print(f"Train balance  -> NEG: {sum(1 for _,l in train if l==0)}  POS: {sum(1 for _,l in train if l==1)}")
print(f"Test  balance  -> NEG: {sum(1 for _,l in test if l==0)}  POS: {sum(1 for _,l in test if l==1)}")
