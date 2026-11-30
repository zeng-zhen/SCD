import math


def summarize(student_stats, train_counts):
    # Each entry contains the test count, correct count, and sum of squared errors for one student.
    if not student_stats:
        raise ValueError("The test split contains no students")
    ranked = sorted(student_stats, key=lambda uid: (train_counts[uid] + student_stats[uid][0], uid))
    tail = [student_stats[uid] for uid in ranked[:max(1, len(ranked) // 2)]]
    total = sum(n for n, _, _ in student_stats.values())
    return {
        "ACC": sum(correct for _, correct, _ in student_stats.values()) / total,
        "RMSE": math.sqrt(sum(error for _, _, error in student_stats.values()) / total),
        "ACC50": sum(correct / n for n, correct, _ in tail) / len(tail),
        "RMSE50": sum(math.sqrt(error / n) for n, _, error in tail) / len(tail),
    }
