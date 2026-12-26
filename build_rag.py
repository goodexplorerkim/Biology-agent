"""
엑셀 지식베이스(misconception_KB.xlsx) → 튜터가 읽는 rag_data.json 변환 코드

사용법 (명령창 또는 Google Colab):
    pip install openpyxl
    python build_rag.py misconception_KB.xlsx rag_data.json

엑셀을 고친 뒤 이 코드를 다시 실행하면 rag_data.json이 새로 만들어진다.
그 파일을 GitHub에 올리면 튜터에 바로 반영된다.

검색 방식: 문자 2-gram TF-IDF + 코사인 유사도
(plant-energy.html 안의 자바스크립트 검색 코드와 똑같은 방식으로 맞춰 두었다)
"""
import json
import math
import re
import sys
from collections import Counter, OrderedDict

import openpyxl


# ------------------------------------------------------------
# 1. 글자 2개씩 자르기 — plant-energy.html의 cleanText / charBigrams와 동일
# ------------------------------------------------------------
def clean_text(text):
    text = re.sub(r"[#*`|>-]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def char_bigrams(text):
    grams = []
    for tok in clean_text(text).split(" "):
        tok = tok.strip()
        if not tok:
            continue
        if len(tok) == 1:
            grams.append(tok)
            continue
        for i in range(len(tok) - 1):
            grams.append(tok[i:i + 2])
    return grams


def vectorize(text, idf):
    grams = [g for g in char_bigrams(text) if g in idf]
    if not grams:
        return {}
    tf = Counter(grams)
    total = len(grams)
    vec = {g: (n / total) * idf[g] for g, n in tf.items()}
    norm = math.sqrt(sum(v * v for v in vec.values())) or 1
    return {g: round(v / norm, 5) for g, v in vec.items()}


# ------------------------------------------------------------
# 2. 엑셀 읽기
# ------------------------------------------------------------
def read_kb(path):
    ws = openpyxl.load_workbook(path, data_only=True).active
    header = [c.value for c in ws[1]]
    rows = []
    for r in ws.iter_rows(min_row=2, values_only=True):
        if not r[0]:
            continue
        row = {h: ("" if v is None else str(v).strip()) for h, v in zip(header, r) if h}
        rows.append(row)
    return rows


# ------------------------------------------------------------
# 3. 검색용 글 / 튜터에게 보여줄 카드 글 만들기
# ------------------------------------------------------------
def search_text(row):
    """검색에 쓰는 부분 — 같은 오개념이면 수준(A~E)이 달라도 똑같다."""
    return " ".join([
        row.get("Misconception", ""),
        row.get("Student Expressions", ""),
        row.get("Concept", ""),
        row.get("Knowledge Text", ""),
        row.get("Keywords", ""),
        row.get("Diagnosis Question", ""),
    ])


def card_text(row):
    """튜터(AI)에게 근거 자료로 넘기는 카드 — 중요한 것을 앞에 둔다."""
    lines = [
        f"[{row['KB_ID']} | {row.get('Achievement Standard', '')} | 성취수준 {row.get('Achievement Level', '')}]",
        f"{row.get('Item Type') or '오개념'}: {row.get('Misconception', '')}",
        f"과학적 개념: {row.get('Knowledge Text', '')}",
        f"학생 표현 예: {row.get('Student Expressions', '')}",
        f"이 수준의 피드백 전략: {row.get('Feedback Strategy', '')}",
    ]
    if row.get("Hint"):
        lines.append(f"힌트: {row['Hint']}")
    lines.append(f"확장 질문: {row.get('Extension Question', '')}")
    if row.get("Avoid"):
        lines.append(f"피해야 할 응답: {row['Avoid']}")
    return "\n".join(lines)


# ------------------------------------------------------------
# 4. 전체 변환
# ------------------------------------------------------------
def build(rows):
    # 오개념(PE01~PE10)별 검색용 글 — IDF는 오개념 단위로 계산
    pe_docs = OrderedDict()
    for row in rows:
        pe = row["KB_ID"].split("-")[0]
        pe_docs.setdefault(pe, search_text(row))

    n = len(pe_docs)
    df = Counter()
    for text in pe_docs.values():
        df.update(set(char_bigrams(text)))
    idf = {g: round(math.log((1 + n) / (1 + d)) + 1, 5) for g, d in df.items()}

    pe_vecs = {pe: vectorize(text, idf) for pe, text in pe_docs.items()}

    # 오개념 목록 — 진단 에이전트가 판단 기준으로 쓴다
    misconceptions = []
    for pe, _ in pe_docs.items():
        row = next(r for r in rows if r["KB_ID"].startswith(pe + "-"))
        misconceptions.append({
            "pe": pe,
            "standard": row.get("Achievement Standard", ""),
            "type": row.get("Item Type") or "오개념",
            "misconception": (("[탐구 오류] " if row.get("Item Type") == "탐구 오류" else "") + row.get("Misconception", "")),
            "expressions": row.get("Student Expressions", ""),
            "correct": row.get("Correct Examples", ""),
        })

    chunks = []
    for row in rows:
        pe, level = row["KB_ID"].split("-")[0], row.get("Achievement Level", "")
        chunks.append({
            "id": row["KB_ID"],
            "pe": pe,
            "level": level,
            "source": "misconception_KB.xlsx",
            "section": row.get("Concept", ""),
            "standards": [row.get("Achievement Standard", "")],
            "text": card_text(row),
            "image": row.get("Image") or None,
            "vec": pe_vecs[pe],
        })

    return {"version": 2, "idf": idf, "misconceptions": misconceptions, "chunks": chunks}


if __name__ == "__main__":
    src = sys.argv[1] if len(sys.argv) > 1 else "misconception_KB.xlsx"
    dst = sys.argv[2] if len(sys.argv) > 2 else "rag_data.json"
    data = build(read_kb(src))
    with open(dst, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)
    print(f"완료: 오개념 {len(data['misconceptions'])}개, 청크 {len(data['chunks'])}개 → {dst}")
