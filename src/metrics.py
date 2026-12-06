"""Các metric cho bước truy hồi (retrieval).

Quy ước: `ranked` là list id nút đã xếp hạng (phần tử đầu là điểm cao nhất),
`gold` là set id đáp án đúng. Mọi id đều là số nguyên (int).
"""


def hit_at_1(ranked, gold):
    """1.0 nếu nút đứng đầu là một đáp án đúng, ngược lại 0.0."""
    if len(ranked) == 0:
        return 0.0
    return 1.0 if ranked[0] in gold else 0.0


def recall_at_k(ranked, gold, k=20):
    """Tỷ lệ đáp án đúng nằm trong k nút đầu tiên."""
    tim_thay = set(ranked[:k]) & set(gold)
    return len(tim_thay) / len(gold)


def f_beta(pred, gold, beta=2.0):
    """F-beta giữa tập dự đoán `pred` và tập đúng `gold` (mặc định F2)."""
    pred, gold = set(pred), set(gold)
    tp = len(pred & gold)
    if tp == 0:
        return 0.0
    p = tp / len(pred)
    r = tp / len(gold)
    b2 = beta ** 2
    return (1 + b2) * p * r / (b2 * p + r)


def evaluate_retrieval(all_ranked, all_gold, k_f2=5):
    """Trung bình 3 metric trên nhiều câu hỏi. Tập dự đoán cho F2 là k_f2 nút đầu."""
    n = len(all_gold)
    return {
        'Hit@1':     sum(hit_at_1(r, g) for r, g in zip(all_ranked, all_gold)) / n,
        'Recall@20': sum(recall_at_k(r, g, 20) for r, g in zip(all_ranked, all_gold)) / n,
        'F2':        sum(f_beta(r[:k_f2], g) for r, g in zip(all_ranked, all_gold)) / n,
    }
