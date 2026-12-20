"""Build v8 Candidate-Ranking & Gloss Store (`data/processed/candidate_store_v8.sqlite`).

Copies `candidate_store_v7.sqlite` -> `candidate_store_v8.sqlite` (never mutates v7), then:
  1. Injects any missing `(source, form)` rows from our newly expanded `master_lexicon.sqlite`
     (+41,475 Daijirin4 em-dash entries!) and `span_train_v8.jsonl`.
  2. Updates `n_gold` empirical priors across all natural streams in `span_train_v8.jsonl`
     (including `aozora_unfiltered_v8`!) with monotone sublinear damping for >6-cand hubs.
  3. Applies ALL v7 + v8 curated gloss fixes (fixing poisoned `たえ/たへ`, `あわや`, `おじ`,
     `あわい`, `はひる/はゐる`, `そう/さう/そふ`, `しょうかい`, `こうほう`, `あい`).
"""

from __future__ import annotations

import json
import re
import shutil
import sqlite3
import time
from collections import Counter, defaultdict
from pathlib import Path

from rich.console import Console

from seiji_seikana.models.candidates import CandidateStore
from seiji_seikana.orthography.profile import PROFILE_STANDARD
from seiji_seikana.orthography.symbolic import build_lattice

console = Console()

REPO_ROOT = Path(__file__).resolve().parents[1]
PROC_DIR = REPO_ROOT / "data" / "processed"
SRC_DB = PROC_DIR / "candidate_store_v7.sqlite"
DST_DB = PROC_DIR / "candidate_store_v8.sqlite"
MASTER_LEX = PROC_DIR / "master_lexicon.sqlite"
TRAIN_JSONL = PROC_DIR / "span_train_v8.jsonl"

NATURAL_STREAMS: frozenset[str] = frozenset(
    {
        "aozora_corpus",
        "aozora_masked",
        "aozora_unfiltered_v8",
        "shinji_kyukana",
        "kyuji_shinkana",
        "modern_epub_masked",
        "nipponica_2022",
        "britannica",
        "masked_dual_nat",
    }
)

_IRASSHA_RE = re.compile(r"いら(?:[っつ]し|しっ|[っつ]せ)")
_MAWA_MAP: dict[str, str] = {
    "まわり": "まはり",
    "まわし": "まはし",
    "まわっ": "まはっ",
    "まわる": "まはる",
    "まわす": "まはす",
}

CURATED_V8_GLOSSES: dict[tuple[str, str], str] = {
    # v7 fixes preserved & sharpened
    ("あい", "あひ"): "合・相・間：あいの手・あいの季節・合間・二つの間",
    ("あい", "あゐ"): "藍：藍染め・藍甕・藍色の植物染料",
    ("あい", "あい"): "愛・哀：深い愛・愛情・ふるさとへの愛・音楽への愛",
    ("あいの手", "あひの手"): "合いの手：三味線・歌・話の合間に入れる調子や掛け声・手拍子",
    ("あいの手", "あいの手"): "愛の手：思いやりや救いの手（愛の手を差し伸べる）",
    ("あいの手", "あゐの手"): "藍の手：藍染めで青く染まった手",
    ("あい染め", "あゐ染め"): "藍染め：藍の染料で布や糸を青く染める伝統染色",
    ("あい染め", "あい染め"): "愛染め：愛の字を当てた表記（まれ）",
    ("あい染め", "あひ染め"): "合染め：中間色の染め（まれ）",
    ("こうしょう", "かうせふ"): "交渉：話し合って折り合いをつける",
    ("こうしょう", "かうしゃう"): "高尚：気品が高く上品なこと",
    ("こうしょう", "かうしょう"): "考証：文献や資料で古い事物を調べる",
    ("よう", "やう"): "様・洋：様子・西洋風・ようだ",
    ("かいてん", "かいてん"): "開店・開展：店を開く・ひろがり展開する",
    ("かんしょう", "かんしゃう"): "鑑賞・感傷：芸術作品を味わう・センチメンタル",
    ("じゃ", "ぢゃ"): "じゃ：断定の助動詞・〜ではないか",
    ("ずる", "ずる"): "〜ずる：サ変動詞の終止・連体（安ずる・論ずる）",
    ("じっと", "ぢっと"): "じっと：動かず静かに見つめる・我慢する",
    ("とう", "たふ"): "塔：高くそびえる建物・仏塔・蒸留塔",
    ("さかい", "さかい"): "さかい：関西の接続助詞（〜だから）",
    ("かん", "かん"): "間・漢・勘：あいだ・中国・直感・感",
    # v8 multi-homophone & literary fixes
    ("しょうかい", "しゃうくわい"): "商会：商業を営む会社・老舗商会・取引先の商会",
    ("しょうかい", "せうかい"): "紹介：人・商品・内容を他へ引き合わせ知らせること",
    ("しょうかい", "せうくわい"): "照会：問い合わせて確かめること・在庫や条件の照会",
    ("こうほう", "くわうほう"): "広報：広く知らせること・市役所の広報課・広報誌",
    ("こうほう", "かうはふ"): "航法：船舶や航空機の航行方法・安全な航法",
    ("こうほう", "こうはう"): "後方：うしろの方・後方確認・後方に控える",
    ("そう", "そう"): "総・双・層・僧：すべて（総復習・総数）・ふたつ・僧侶",
    ("そう", "さう"): "然う・そう：そのように・そうだ・そうして",
    ("そう", "そふ"): "沿う・添う：そばに従う・ならんで進む",
    ("たえ", "たえ"): "絶え：とだえる・なくなる・息や音が絶える",
    ("たえ", "たへ"): "堪え・耐え：こらえる・がまんする・寒さや苦しさに耐える",
    ("すえ", "すえ"): "饐え：食べ物が腐って酸っぱくなること",
    ("すえ", "すゑ"): "据え・末・陶：灸を据える・物を置く・枝の先端・終わり",
    ("ようか", "やうか"): "八日・養家：月の八日目（八日と十日の間）・養子に入った家",
    ("おじ", "をぢ"): "叔父・伯父・小父：父母の兄弟・おじさん",
    ("おじ", "おぢ"): "祖父・翁：父母の父・おじいさん",
    ("あわい", "あはひ"): "間・あわい：物と物とのあいだ・すきま・境目",
    ("あわい", "あはい"): "淡い：色や味がうすい・ほのかである",
    ("あわや", "あはや"): "あはや：危うく・もう少しのところで",
    ("はいる", "はひる"): "入る：中へ進む・部屋や山や建物に入る・入場する",
    ("はいる", "はゐる"): "は居る：そこには存在する・そこには居る",
    ("はいっ", "はひっ"): "入っ：中へ進んだ・部屋や駅舎に入った",
    ("はいっ", "はゐっ"): "は居っ：そこには居った",
    ("はいら", "はひら"): "入ら：中へ入らない",
    ("はいら", "はゐら"): "は居ら：そこには居らない",
    ("はいれ", "はひれ"): "入れ：中へ入れる・入れば",
    ("はいれ", "はゐれ"): "は居れ：そこには居れば",
    ("はいり", "はひり"): "入り：中へ入り",
    ("はいり", "はゐり"): "は居り：そこには居り",
    # v8.1 ambiguous 交ぜ書き & multi-homophone glosses
    ("しん食", "浸蝕"): "浸蝕：水・波・風・雨などが海岸や岩石・土壌を削り取る自然の作用",
    ("しん食", "侵蝕"): "侵蝕：病魔・虫歯・権利・領土・組織や心を少しずつおかしむしばむこと",
    ("せい算", "精算"): "精算：運賃・交通費・経費・立て替え金などの金額を細かく計算して決着すること",
    ("せい算", "清算"): "清算：会社・法人の解散に伴う財産整理、借金や過去の因縁・関係にけりをつけること",
    ("よう解", "溶解"): "溶解：食塩・砂糖・気体などの物質が水や溶媒に溶けて均一な溶液になること",
    ("よう解", "熔解"): "熔解：鉄・金属・鉱石・ガラス・岩石などの固体が高温・熱でどろどろに溶けること",
    ("かい滅", "潰滅"): "潰滅：敵軍・部隊・組織・勢力・一派が打ち破られて総崩れになり滅びること",
    ("かい滅", "壞滅"): "壞滅：地震・津波・空襲・火災・災害などで街・建物・インフラが跡形もなく壊れ滅びること",
    ("ようてん", "えうてん"): "要点：話・文章・授業・試験などの中心となる大切なポイント・まとめ",
    ("ようてん", "やうてん"): "陽転：ツベルクリン反応やウイルス検査などの結果が陰性から陽性に変わること",
    ("画す", "劃す"): "劃す：一線を画す・境界や時代を区切り分ける・境目を定める",
    ("画す", "畫す"): "畫す：絵や図を描く・計画やはかりごとを企てる",
}


def damped_count(raw_c: int, power: float = 0.4, scale: float = 5.0) -> int:
    if raw_c <= 0:
        return 0
    return max(1, round((raw_c**power) * scale))


def clean_label_form(modern: str, source: str, gold_form: str) -> str:
    if source == "いら" and gold_form == "ゐら" and _IRASSHA_RE.search(modern):
        return "いら"
    if source in _MAWA_MAP and gold_form == source:
        return _MAWA_MAP[source]
    return gold_form


def main() -> None:
    t0 = time.time()
    if not SRC_DB.exists():
        raise FileNotFoundError(SRC_DB)
    if not TRAIN_JSONL.exists():
        raise FileNotFoundError(TRAIN_JSONL)

    # 1. Count natural standard-profile spans from span_train_v8.jsonl
    counts: defaultdict[str, Counter[str]] = defaultdict(Counter)
    sakai_seen: Counter[str] = Counter()
    n_rows = n_spans = 0
    with TRAIN_JSONL.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("stream", "") not in NATURAL_STREAMS:
                continue
            prof = r.get("profile", {})
            if prof.get("jion", "on") != "on" or prof.get("kakikae", "standard") != "standard":
                continue
            n_rows += 1
            modern = r.get("modern", "")
            for lb in r.get("labels", []):
                src = lb["source"]
                gf = clean_label_form(modern, src, lb["gold_form"])
                if src in ("さかい", "すかい") and gf == src:
                    if sakai_seen[src] >= 15:
                        continue
                    sakai_seen[src] += 1
                counts[src][gf] += 1
                n_spans += 1
    console.print(
        f"Counted [bold]{n_spans:,}[/bold] natural train spans across [bold]{n_rows:,}[/bold] rows "
        f"({len(counts):,} unique sources)"
    )

    # 2. Copy v7 store -> tmp v8 store
    tmp_db = DST_DB.with_suffix(".sqlite.tmp")
    if tmp_db.exists():
        tmp_db.unlink()
    shutil.copy2(SRC_DB, tmp_db)

    # Load headword lookup from expanded master_lexicon.sqlite for any newly added (src, form)
    lex_hw: dict[tuple[str, str], tuple[str, int]] = {}
    if MASTER_LEX.exists():
        lcon = sqlite3.connect(str(MASTER_LEX))
        for mk, rk, hw in lcon.execute("SELECT modern_kana, rekishi_kana, headwords FROM kana_map"):
            prev = lex_hw.get((mk, rk))
            if prev is None:
                lex_hw[(mk, rk)] = (hw, 1)
            else:
                merged_hw = prev[0] if not hw or hw in prev[0] else (f"{prev[0]}・{hw}" if prev[0] else hw)
                lex_hw[(mk, rk)] = (merged_hw[:60], prev[1] + 1)
        lcon.close()

    conn = sqlite3.connect(str(tmp_db))
    try:
        existing: set[tuple[str, str]] = set()
        by_src: defaultdict[str, list[tuple[str, int, int]]] = defaultdict(list)
        for src, form, n_gold, n_lex in conn.execute("SELECT source, form, n_gold, n_lex FROM cand"):
            existing.add((src, form))
            by_src[src].append((form, int(n_gold), int(n_lex)))

        # Insert any newly attested (src, form) from v8 train
        inserts: list[tuple[str, str, int, int, int, str, str]] = []
        for src, fcounts in counts.items():
            for form, cnt in fcounts.items():
                if (src, form) not in existing:
                    hw, n_lex = lex_hw.get((src, form), ("", 0))
                    gloss = f"{hw}（{form}）" if hw else f"{src}（{form}）"
                    inserts.append((src, form, cnt, n_lex, 0, "", gloss))
                    existing.add((src, form))
                    by_src[src].append((form, cnt, n_lex))
        if inserts:
            conn.executemany(
                "INSERT OR IGNORE INTO cand (source, form, n_gold, n_lex, jion, kakikae_tier, gloss) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                inserts,
            )

        # Update n_gold counts with damping on >6-cand hubs
        updates: list[tuple[int, str, str]] = []
        for src, rows in by_src.items():
            src_train = counts.get(src)
            is_gt6 = len(rows) > 6
            if not src_train and not is_gt6:
                continue
            for form, orig_ng, _ in rows:
                t_cnt = src_train.get(form, 0) if src_train else 0
                # For おじ, use clean v8 counts so polluted v7 おぢ(213) doesn't overpower をぢ
                raw_c = t_cnt if src == "おじ" and t_cnt > 0 else max(orig_ng, t_cnt)
                new_ng = damped_count(raw_c) if is_gt6 else raw_c
                if new_ng != orig_ng:
                    updates.append((new_ng, src, form))

        conn.executemany("UPDATE cand SET n_gold = ? WHERE source = ? AND form = ?", updates)

        # Apply curated v8 glosses
        n_gu = n_gi = 0
        for (src, form), gloss in CURATED_V8_GLOSSES.items():
            cur = conn.execute(
                "UPDATE cand SET gloss = ? WHERE source = ? AND form = ?", (gloss, src, form)
            )
            if cur.rowcount > 0:
                n_gu += 1
            else:
                t_cnt = counts.get(src, {}).get(form, 0)
                conn.execute(
                    "INSERT INTO cand (source, form, n_gold, n_lex, jion, kakikae_tier, gloss) "
                    "VALUES (?, ?, ?, 1, 0, '', ?)",
                    (src, form, t_cnt, gloss),
                )
                n_gi += 1

        conn.commit()
    finally:
        conn.close()

    tmp_db.replace(DST_DB)
    console.print(
        f"[bold green]Built {DST_DB} in {time.time() - t0:.1f}s![/bold green]\n"
        f"  Inserted new (source, form): {len(inserts):,} | Updated n_gold: {len(updates):,} | "
        f"Curated glosses: {n_gu} updated, {n_gi} inserted"
    )

    # Quick sanity check via CandidateStore
    st = CandidateStore(DST_DB)
    try:
        for src, sent in [
            ("たえ", "寒さにたえながら歩く。"),
            ("しょうかい", "取引先のしょうかいへ送る。"),
            ("こうほう", "市役所のこうほう課と安全なこうほう。"),
            ("あい", "あい染めの工房であいの手を入れる。"),
            ("はいる", "山にはいると鳥が鳴く。"),
            ("おじ", "おじが訪ねてきた。"),
        ]:
            spans = [sp for sp in build_lattice(sent, PROFILE_STANDARD) if sp.is_ambiguous and sp.source == src]
            if spans:
                ranked = st.candidates(spans[0], PROFILE_STANDARD, k=6)
                console.print(f"  [{src}] -> {[(c.form, round(c.prior, 2), c.gloss[:18]) for c in ranked]}")
    finally:
        st.close()


if __name__ == "__main__":
    main()
