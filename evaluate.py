import re
from rag import Index, NOT_FOUND
# question, source file number, text the right chunk must contain (None = unanswerable)
CASES = [
 ("What is the FD rate for senior citizens for 1 year?", 1, "8.00%"),
 ("What is the penalty for breaking a fixed deposit early?", 1, "1.00%"),
 ("Can I trade bitcoin?", 1, "cryptocurrency"),
 ("When is a failed UPI transaction refunded?", 2, "T+2"),
 ("What is the UPI limit after resetting my PIN?", 2, "5,000"),
 ("What is the annual fee waiver spend for the Luxe credit card?", 3, "waived"),
 ("How is the minimum amount due calculated?", 3, "MAD is calculated"),
 ("What interest do savings balances above 10 lakh earn?", 4, "7.00%"),
 ("How much does a physical debit card cost?", 4, "199"),
 ("What is the personal loan foreclosure charge?", 5, "foreclosure charge"),
 ("What credit score is needed for a personal loan?", 5, "Minimum Score"),
 ("What are the Video KYC operating hours?", 6, "9:00 AM"),
 ("What is the fraud helpline number?", 6, "1800-346-2273"),
 ("Who won the cricket world cup?", None, None),
 ("What is the weather in Mumbai today?", None, None),
 ("Do you sell travel insurance policies?", None, None),
]
idx = Index()
hit = rr = correct = cited = grounded = refused = 0
pos = [c for c in CASES if c[1]]
for q, f, gold in CASES:
    res = idx.answer(q)
    if not f:
        refused += res["answer"] == NOT_FOUND
        continue
    ok = lambda c: c["file"] == f"sample_{f}.pdf" and gold.lower() in c["text"].lower()
    rank = next((i for i, c in enumerate(idx.search(q), 1) if ok(c)), 0)
    hit += bool(rank); rr += 1 / rank if rank else 0
    good = gold.lower() in res["answer"].lower()
    correct += good; cited += any(ok(c) for c in res["sources"][:1])
    ctx = " ".join(c["text"] for c in res["sources"])
    nums = re.findall(r"\d[\d,.]*\d", re.sub(r"\[\d+\]", "", res["answer"]))
    grounded += bool(res["sources"]) and all(n in ctx for n in nums)
    if not (rank and good): print("MISS:", q, "| rank", rank)
n, neg = len(pos), len(CASES) - len(pos)
print(f"chunks={len(idx.chunks)} hit@4={hit/n:.2f} MRR={rr/n:.2f} correct={correct/n:.2f} "
      f"top_citation={cited/n:.2f} numeric_grounded={grounded/n:.2f} refusal={refused/neg:.2f}")
