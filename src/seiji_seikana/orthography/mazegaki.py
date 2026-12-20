"""Zero-false-positive 交ぜ書き (Mazegaki) -> 正字 Restoration Engine.

Active ONLY when `profile.mazegaki == MazegakiMode.ON` so `PROFILE_STANDARD`
(`MazegakiMode.OFF`) stays 100% bit-for-bit identical on all historical benchmarks.

Architecture (2 layers):
1. Layer 1 (`MAZEGAKI_SEIIJI_MAP`): Curated kanji+hiragana 交ぜ書き -> authentic 正字
   dictionary (~340+ newspaper/NHK/legal/medical/literary compounds). Every key
   contains both kanji and hiragana (never pure-hiragana wago), and every value uses
   canonical Unified CJK 正字 verified against `master_kanji_tables.json`.
   Matched longest-first across both multi-token Sudachi splits (e.g. `処方|せ|ん`,
   `べっ|視`, `ちょう|発`) and compound noun tokens (e.g. `データ改ざん`, `脳梗そく`)
   with strict hiragana word-boundary and grammatical guards.
2. Layer 2 (`restore_mazegaki_auto`): Automatic Sudachi `normalized_form()` fallback
   for unseen Sino-Japanese kanji+hiragana `名詞`/`形状詞` tokens (e.g. `たんぱく質` ->
   `蛋白質`, `すい臓` -> `膵臟`, `せき髄` -> `脊髓`, `でん粉` -> `澱粉`), guarded by:
   - Pure-kanji `normalized_form()` strictly adding kanji (`kanji_count(nf) > kanji_count(surf)`)
     so okurigana stripping (`祭り` -> `祭`, `隣り` -> `隣`) and reduplication (`人びと` -> `人々`)
     are never triggered.
   - `MAZEGAKI_WAGO_BLOCKLIST` + native wago prefix/suffix guards (`お`/`ご`/`ひと`/`ふた`/`み`,
     `ども`/`たち`/`まで`/`もと`/`なか`/`べ`/`くず`/`か国` etc.).
"""

from __future__ import annotations

import re
from collections.abc import Callable

_KANJI_RE = re.compile(r"[\u4E00-\u9FFF]")
_PURE_KANJI_NO_ODORI_RE = re.compile(r"^[\u4E00-\u9FFF]+$")
_HIRA_CHAR_RE = re.compile(r"[ぁ-ん]")

# ---------------------------------------------------------------------------
# Layer 1: Curated kanji+hiragana 交ぜ書き -> canonical 正字
# Every key has >= 1 kanji AND >= 1 hiragana; every value is authentic 正字.
# ---------------------------------------------------------------------------
MAZEGAKI_SEIIJI_MAP: dict[str, str] = {
    # --- High-frequency news / cyber / legal / politics / medical ---
    "改ざん": "改竄",
    "隠ぺい": "隱蔽",
    "破たん": "破綻",
    "漏えい": "漏洩",
    "き損": "毀損",
    "ら致": "拉致",
    "ひぼう中傷": "誹謗中傷",
    "わいせつ罪": "猥褻罪",
    "わいせつ物": "猥褻物",
    "わいせつ行為": "猥褻行爲",
    "人権じゅうりん": "人權蹂躙",
    "主権じゅうりん": "主權蹂躙",
    "領土じゅうりん": "領土蹂躙",
    "いん滅": "湮滅",
    "あっ旋": "斡旋",
    "まん延": "蔓延",
    "わい曲": "歪曲",
    "ねつ造": "捏造",
    "抜すい": "拔萃",
    "ちょう発": "挑發",
    "遮だん": "遮斷",
    "戦りつ": "戰慄",
    "処方せん": "處方箋",
    "覚せい剤": "覺醒劑",
    "抗がん剤": "抗癌劑",
    "骨粗しょう症": "骨粗鬆症",
    "骨そしょう症": "骨粗鬆症",
    "歯そう膿漏": "齒槽膿漏",
    "水ぼうそう": "水疱瘡",
    "軽べつ": "輕蔑",
    "対じ": "對峙",
    "弾がい": "彈劾",
    "撤ぱい": "撤廢",
    "鉄つい": "鐵槌",
    "伝ぱ": "傳播",
    "怒とう": "怒濤",
    "投てき": "投擲",
    "かん詰": "罐詰",
    "だ落": "墮落",
    "補てん": "補塡",
    "れん価": "廉價",
    "のう胞": "囊胞",
    "あ然": "啞然",
    "完ぺき": "完璧",
    "危ぐ": "危惧",
    "忌たん": "忌憚",
    "禁こ": "禁錮",
    "緊ばく": "緊縛",
    "掘さく": "掘削",
    "決かい": "決壞",
    "血しょう": "血漿",
    "枯かつ": "枯渴",
    "梗そく": "梗塞",
    "骨とう品": "骨董品",
    "骨とう": "骨董",
    "混とん": "混沌",
    "さっ新": "刷新",
    "惨たん": "慘澹",
    "残がい": "殘骸",
    "執よう": "執拗",
    "手じょう": "手錠",
    "手りゅう弾": "手榴彈",
    "招へい": "招聘",
    "焦そう": "焦燥",
    "推こう": "推敲",
    "推せん": "推薦",
    "清れん": "清廉",
    "精ち": "精緻",
    "洗れん": "洗練",
    "せん望": "羨望",
    "ぜん息": "喘息",
    "前しょう戦": "前哨戰",
    "双へき": "雙璧",
    "掃とう": "掃蕩",
    "操じゅう": "操縱",
    "相ぼう": "相貌",
    "贈わい": "贈賄",
    "造けい": "造詣",
    "妥きょう": "妥協",
    "台とう": "擡頭",
    "治ゆ": "治癒",
    "稚せつ": "稚拙",
    "遅たい": "遲滯",
    "窒そく": "窒息",
    "中すう": "中樞",
    "抽せん": "抽籤",
    "駐とん": "駐屯",
    "聴かく": "聽覺",
    "鳥かん": "鳥瞰",
    "沈うつ": "沈鬱",
    "沈でん": "沈澱",
    "沈たい": "沈滯",
    "鎮こん": "鎭魂",
    "陳ぷ": "陳腐",
    "陳ふ": "陳腐",
    "追とう": "追悼",
    "停たい": "停滯",
    "抵しょく": "抵觸",
    "てい触": "抵觸",
    "泥すい": "泥醉",
    "摘はつ": "摘發",
    "敵がい心": "敵愾心",
    "天がい": "天涯",
    "添さく": "添削",
    "転ぷく": "顚覆",
    "吐ろ": "吐露",
    "徒ろう": "徒勞",
    "渡こう": "渡航",
    "途たん": "塗炭",
    "倒さく": "倒錯",
    "唐とつ": "唐突",
    "島しょ": "島嶼",
    "棟りょう": "棟梁",
    "盗さつ": "盜撮",
    "淘た": "淘汰",
    "等かん": "等閑",
    "答べん": "答辯",
    "踏しゅう": "踏襲",
    "陶すい": "陶醉",
    "頭かく": "頭角",
    "導火せん": "導火線",
    "洞さつ": "洞察",
    "匿めい": "匿名",
    "頓ざ": "頓挫",
    "貪よく": "貪慾",
    "貪らん": "貪婪",
    # --- Hiragana-initial 交ぜ書き ---
    "べっ視": "蔑視",
    "てい結": "締結",
    "はん濫": "氾濫",
    "ほう起": "蜂起",
    "しん酌": "斟酌",
    "ぜい弱": "脆弱",
    "ねん出": "捻出",
    "ふ敗": "腐敗",
    "へい害": "弊害",
    "ぼっ興": "勃興",
    "よう護": "擁護",
    "り患": "罹患",
    "ろ過": "濾過",
    "ふ頭": "埠頭",
    "うん蓄": "蘊蓄",
    "がん具": "玩具",
    "けん制": "牽制",
    "しゅう恥": "羞恥",
    "そう失": "喪失",
    "だ捕": "拿捕",
    "い縮": "萎縮",
    "いっ脱": "逸脫",
    "おう歌": "謳歌",
    "おう吐": "嘔吐",
    "かく乱": "攪亂",
    "かん口令": "箝口令",
    "きょ出": "醵出",
    "ぐ犯": "虞犯",
    "けい留": "繫留",
    "けん引": "牽引",
    "けん悪": "嫌惡",
    "ごう慢": "傲慢",
    "さい配": "采配",
    "ざ折": "挫折",
    "さん奪": "簒奪",
    "しっ責": "叱責",
    "しゅん工": "竣工",
    "しょく罪": "贖罪",
    "じん帯": "靱帶",
    "すい星": "彗星",
    "せい惨": "凄慘",
    "せつ盗": "竊盜",
    "せん越": "僭越",
    "せん滅": "殲滅",
    "そ上": "遡上",
    "そ害": "阻害",
    "そ止": "阻止",
    "そう乱": "騷亂",
    "たん溺": "耽溺",
    "ち密": "緻密",
    "ちょ突": "猪突",
    "ちょう戒": "懲戒",
    "と殺": "屠殺",
    "とう汰": "淘汰",
    "とう本": "謄本",
    "ばい菌": "黴菌",
    "ばい煙": "煤煙",
    "ばく露": "暴露",
    "ばん回": "挽回",
    "ひ免": "罷免",
    "び漫": "瀰漫",
    "ふ瞰": "俯瞰",
    "ふ食": "腐蝕",
    "ふん飾": "粉飾",
    "べん償": "辨償",
    "ぼう読": "冒瀆",
    "ぼう大": "厖大",
    "ほう助": "幫助",
    "ほう慢": "放漫",
    "めい想": "瞑想",
    "めい福": "冥福",
    "もう羅": "網羅",
    "ゆ着": "癒着",
    "よう撃": "邀擊",
    "よう壁": "擁壁",
    "ら列": "羅列",
    "らん用": "濫用",
    "らん伐": "濫伐",
    "らん獲": "濫獲",
    "り災": "罹災",
    "り病": "罹病",
    "りゅう弾": "榴彈",
    "りん酸": "燐酸",
    "れい属": "隸屬",
    "ろう城": "籠城",
    "ろう断": "壟斷",
    "わい談": "猥談",
    "わい雑": "猥雜",
    "う回": "迂回",
    "う回路": "迂回路",
    "しょう油": "醬油",
    "たんぱく質": "蛋白質",
    "でん粉": "澱粉",
    "すい臓": "膵臟",
    "じん肺": "塵肺",
    "せき髄": "脊髓",
    "こう原病": "膠原病",
    "ぼうこう炎": "膀胱炎",
    "はん点": "斑點",
    "し好品": "嗜好品",
    "と畜場": "屠畜場",
    "うつ病": "鬱病",
    "そう鬱": "躁鬱",
    "かい瘍": "潰瘍",
    "こん睡": "昏睡",
    "せん妄": "譫妄",
    "けん怠感": "倦怠感",
    "けん怠": "倦怠",
    "こう着": "膠着",
    "ちょう落": "凋落",
    "ぼっ発": "勃發",
    "まっ殺": "抹殺",
    "まっ消": "抹消",
    "えん罪": "冤罪",
    "えん曲": "婉曲",
    "かい離": "乖離",
    "き憂": "杞憂",
    "きょう持": "矜持",
    "くっ辱": "屈辱",
    "けい蒙": "啓蒙",
    "けん責": "譴責",
    "けん騒": "喧騷",
    "ご謬": "誤謬",
    "あい路": "隘路",
    "ろう絡": "籠絡",
    "わい小": "矮小",
    "ひ護": "庇護",
    "ふ設": "敷設",
    "へん纂": "編纂",
    "編さん": "編纂",
    # --- Kanji-initial 交ぜ書き (A-Z / あ-ん order) ---
    "愛がん": "愛玩",
    "暗しょう": "暗礁",
    "委しょく": "委囑",
    "一べつ": "一瞥",
    "一もう打尽": "一網打盡",
    "陰うつ": "陰鬱",
    "鋭びん": "銳敏",
    "汚じょく": "汚辱",
    "臆そく": "臆測",
    "加たん": "加擔",
    "仮たく": "假託",
    "華しゃ": "華奢",
    "壊そ": "壞疽",
    "開びゃく": "開闢",
    "懐じゅう": "懷柔",
    "滑たく": "滑澤",
    "干ばつ": "干魃",
    "肝じん": "肝腎",
    "貫ろく": "貫祿",
    "間げき": "間隙",
    "虐さつ": "虐殺",
    "窮くつ": "窮屈",
    "矯せい": "矯正",
    "驚がく": "驚愕",
    "曲かい": "曲解",
    "愚ろう": "愚弄",
    "軍ばつ": "軍閥",
    "慶ちょう": "慶弔",
    "警ら": "警邏",
    "欠けつ": "欠缺",
    "減さつ": "減殺",
    "誇しょう": "誇稱",
    "広ばく": "廣漠",
    "拘きん": "拘禁",
    "硬ちょく": "硬直",
    "高とう": "高騰",
    "高まん": "高慢",
    "剛けん": "剛健",
    "左せん": "左遷",
    "採くつ": "採掘",
    "錯そう": "錯綜",
    "賛び": "讚美",
    "残ぎゃく": "殘虐",
    "死がい": "死骸",
    "私ふく": "私腹",
    "自ちょう": "自嘲",
    "自ぼう自棄": "自暴自棄",
    "失つい": "失墜",
    "嫉と": "嫉妬",
    "借かん": "借款",
    "収らん": "收攬",
    "収わい": "收賄",
    "就しん": "就寢",
    "宿あ": "宿痾",
    "傷こん": "傷痕",
    "食ぜん": "食膳",
    "触ばい": "觸媒",
    "心すい": "心醉",
    "浸しゅつ": "浸出",
    "浸とう": "滲透",
    "真し": "眞摯",
    "真ずい": "眞髓",
    "神ずい": "神髓",
    "親ぼく": "親睦",
    "尋もん": "尋問",
    "清そ": "清楚",
    "声えん": "聲援",
    "掣ちゅう": "掣肘",
    "せい肘": "掣肘",
    "切さく": "切削",
    "切ぱく": "切迫",
    "折ちゅう": "折衷",
    "折しょう": "折衝",
    "接しゅ": "接種",
    "絶さん": "絶讚",
    "先べん": "先鞭",
    "千へん一律": "千篇一律",
    "占きょ": "占據",
    "専おう": "專橫",
    "狙げき": "狙擊",
    "粗ぼう": "粗暴",
    "塑せい": "塑性",
    "双ぼう": "雙眸",
    "草そう": "草創",
    "壮れつ": "壯烈",
    "騒ぜん": "騷然",
    "即ざ": "卽座",
    "捕そく": "捕捉",
    "束ばく": "束縛",
    "卒じ": "卒爾",
    "卒とう": "卒倒",
    "打げき": "打擊",
    "妥けつ": "妥結",
    "体さい": "體裁",
    "怠だ": "怠惰",
    "代べん": "代辯",
    "卓えつ": "卓越",
    "拓ほん": "拓本",
    "達がん": "達眼",
    "奪かん": "奪還",
    "奪しゅ": "奪取",
    "単とう": "單刀",
    "端しょ": "端緖",
    "端ちょ": "端緖",
    "端てき": "端的",
    "鍛れん": "鍛鍊",
    "団らん": "團欒",
    "弾あつ": "彈壓",
    "弾きゅう": "彈糾",
    "断がい": "斷崖",
    "断こ": "斷乎",
    "談ごう": "談合",
    "談ぱん": "談判",
    "痴ほう": "癡呆",
    "逐ご": "逐語",
    "秩じょ": "秩序",
    "茶ばん": "茶番",
    "中しょう": "中傷",
    "中ぜつ": "中絶",
    "中よう": "中庸",
    "仲さい": "仲裁",
    "彫こく": "彫刻",
    "張ほん人": "張本人",
    "朝けん": "朝見",
    "眺ぼう": "眺望",
    "聴しゅ": "聽取",
    "超えつ": "超越",
    "超ぜん": "超然",
    "跳やく": "跳躍",
    "頂だい": "頂戴",
    "勅めい": "敕命",
    "沈ぼつ": "沈沒",
    "沈もく": "沈默",
    "鎮あつ": "鎭壓",
    "鎮せい": "鎭靜",
    "陳じゅつ": "陳述",
    "陳べん": "陳辯",
    "陳れつ": "陳列",
    "追しょう": "追從",
    "追ぜん": "追善",
    "墜らく": "墜落",
    "通ぎょう": "通曉",
    "通へい": "通弊",
    "通ぺい": "通弊",
    "痛こん": "痛恨",
    "痛せつ": "痛切",
    "痛ば": "痛罵",
    "痛れつ": "痛烈",
    "低めい": "低迷",
    "低らく": "低落",
    "低れん": "低廉",
    "偵さつ": "偵察",
    "提そ": "提訴",
    "貞そう": "貞操",
    "泥ねい": "泥濘",
    "摘しゅつ": "摘出",
    "摘よう": "摘要",
    "適ぎ": "適宜",
    "徹てい": "徹底",
    "撤きょ": "撤去",
    "撤たい": "撤退",
    "鉄ぺき": "鐵壁",
    "天けい": "天啓",
    "天ぷ": "天賦",
    "典けい": "典型",
    "転きょ": "轉居",
    "転しゃ": "轉寫",
    "点とう": "點燈",
    "点めつ": "點滅",
    "伝き": "傳奇",
    "伝せつ": "傳說",
    "伝ぱん": "傳搬",
    "堵れつ": "堵列",
    "塗まつ": "塗抹",
    "徒しゅ": "徒手",
    "徒とう": "徒黨",
    "渡らい": "渡來",
    "登はん": "登攀",
    "途ぜつ": "途絶",
    "度きょう": "度胸",
    "怒ば": "怒罵",
    "倒かい": "倒壞",
    "冬みん": "冬眠",
    "凍けつ": "凍結",
    "悼じ": "悼辭",
    "投こう": "投降",
    "東ぜん": "東漸",
    "桃げん": "桃源",
    "盗しゅ": "盜取",
    "盗ちょう": "盜聽",
    "湯じ": "湯治",
    "湯とう": "湯桶",
    "当がい": "當該",
    "当ざ": "當座",
    "痘そう": "痘瘡",
    "統かつ": "統括",
    "統さい": "統裁",
    "統そつ": "統率",
    "討ばつ": "討伐",
    "謄しゃ": "謄寫",
    "謄ほん": "謄本",
    "踏は": "踏破",
    "逃ぼう": "逃亡",
    "逃ひ": "逃避",
    "透てつ": "透徹",
    "陶や": "陶冶",
    "頭ち": "頭地",
    "独さい": "獨裁",
    "独しゃく": "獨酌",
    "独だん": "獨斷",
    "読は": "讀破",
    "突じょ": "突如",
    "突ぱつ": "突發",
    "突ぴ": "突飛",
    "遁そう": "遁走",
}

# Context-ambiguous 交ぜ書き -> multiple authentic 正字 candidates for neural disambiguation.
# First candidate is the safe symbolic default; the neural span scorer picks in context.
MAZEGAKI_AMBIGUOUS_MAP: dict[str, tuple[str, ...]] = {
    "しん食": ("浸蝕", "侵蝕"),  # 水・風による浸蝕 vs 病魔・権利の侵蝕
    "せい算": ("精算", "清算"),  # 運賃・経費の精算 vs 会社・過去の清算
    "よう解": ("溶解", "熔解"),  # 溶媒に溶かす溶解 vs 高熱で溶かす熔解
    "かい滅": ("潰滅", "壞滅"),  # 敵軍・組織の潰滅 vs 災害・物理的壞滅
}

# Sorted longest-first for sub-compound matching inside single tokens (e.g. データ改ざん)
_MAZEGAKI_KEYS_BY_LEN: tuple[str, ...] = tuple(
    sorted(MAZEGAKI_SEIIJI_MAP.keys(), key=len, reverse=True)
)
# Safe pre-tokenization table for curated & ambiguous entries whose hiragana substring has >= 2 chars.
# Pre-splitting these prevents Sudachi from gluing adjacent particles onto unknown mazegaki
# (e.g. `これは鉄ついである` -> `鉄|ついで`, `これはわい談` -> `はわい|談`, `波でしん食` -> `でし|ん|食`).
# Single-hiragana entries (like `き損`, `り病`, `と殺`, `ら列`, `う回`) stay strictly on
# Sudachi token boundaries in `match_mazegaki_stream` to guarantee 0 false positives.
_PRETOKEN_KEYS: tuple[str, ...] = tuple(
    sorted(
        {
            k
            for k in (*MAZEGAKI_SEIIJI_MAP.keys(), *MAZEGAKI_AMBIGUOUS_MAP.keys())
            if sum(len(m.group(0)) for m in re.finditer(r"[ぁ-ん]+", k)) >= 2
        },
        key=len,
        reverse=True,
    )
)
_MIN_PRETOKEN_LEN: int = min((len(k) for k in _PRETOKEN_KEYS), default=3)
_PRETOKEN_RE = re.compile("|".join(re.escape(k) for k in _PRETOKEN_KEYS))
_PRETOKEN_FIRST_CHARS: frozenset[str] = frozenset(k[0] for k in _PRETOKEN_KEYS)
_PRETOKEN_BY_PREFIX2: dict[str, tuple[str, ...]] = {}
for _pk in _PRETOKEN_KEYS:
    _p2 = _pk[:2]
    _PRETOKEN_BY_PREFIX2[_p2] = (*_PRETOKEN_BY_PREFIX2.get(_p2, ()), _pk)

_META_MAZE_LEFT_RE = re.compile(
    r"(?:交ぜ書き|混ぜ書き|まぜがき|仮名交じり|かな交じり|平仮名表記|ひらがな表記|代用表記|新聞表記|常用漢字外|表外漢字|当て字)"
)
_META_MAZE_RIGHT_DIRECT_RE = re.compile(
    r"^(?:という|といった|などの|のような)?(?:交ぜ書き|混ぜ書き|まぜがき|表記|書き方|綴り)"
)
_META_MAZE_RIGHT_TOPIC_RE = re.compile(
    r"^(?:は|とは|を).{0,18}(?:交ぜ書き|混ぜ書き|まぜがき|漢字で書|正字で書|本来の漢字|代用表記|表記)"
)


def is_meta_mazegaki_quote(text: str, start: int, end: int) -> bool:
    """Return True when `text[start:end]` is a standalone quoted 交ぜ書き (`「改ざん」`)
    used meta-linguistically to discuss the mazegaki spelling itself (use–mention guard).
    """
    n = len(text)
    if start <= 0 or end >= n:
        return False
    if (text[start - 1], text[end]) not in (("「", "」"), ("『", "』")):
        return False

    # Same-sentence immediate left context (up to 28 chars before opening quote)
    left_raw = text[max(0, start - 29) : start - 1]
    for sep in ("。", "！", "？", "\n"):
        if sep in left_raw:
            left_raw = left_raw.rsplit(sep, 1)[-1]
    if _META_MAZE_LEFT_RE.search(left_raw):
        return True

    # Same-sentence immediate right context (up to 36 chars after closing quote)
    right_raw = text[end + 1 : min(n, end + 37)]
    for sep in ("。", "！", "？", "\n"):
        if sep in right_raw:
            right_raw = right_raw.split(sep, 1)[0]
    if _META_MAZE_RIGHT_DIRECT_RE.match(right_raw):
        return True
    return bool(_META_MAZE_RIGHT_TOPIC_RE.match(right_raw))

_MAZEGAKI_BY_PREFIX2: dict[str, tuple[tuple[int, str], ...]] = {}
for _rank, _mk in enumerate(_MAZEGAKI_KEYS_BY_LEN):
    _mp2 = _mk[:2]
    _MAZEGAKI_BY_PREFIX2[_mp2] = (*_MAZEGAKI_BY_PREFIX2.get(_mp2, ()), (_rank, _mk))
_MAX_MAZEGAKI_TOKENS = 4

# ---------------------------------------------------------------------------
# Layer 2 guards: native wago compounds, honorifics, counters, wago suffixes
# ---------------------------------------------------------------------------
MAZEGAKI_WAGO_BLOCKLIST: frozenset[str] = frozenset(
    {
        "子ども",
        "くず湯",
        "おり紙",
        "あい染め",
        "ふじ山",
        "ふじ棚",
        "みず車",
        "かざ車",
        "くち紅",
        "ひと昔",
        "ふた昔",
        "ひと夏",
        "み言葉",
        "お前",
        "お宅",
        "お城",
        "お寺",
        "お湯",
        "お酒",
        "お花",
        "お茶",
        "お菓子",
        "ご飯",
        "ご馳走",
        "お上",
        "わき目",
        "わき道",
        "今まで",
        "一しよ",
        "兄き",
        "姉き",
        "友だち",
        "紙くず",
        "木くず",
        "鉄くず",
        "か国",
        "か月",
        "か所",
        "か年",
        "か条",
        "取り組み",
        "見直し",
    }
)

# Leading honorific / native wago prefixes before a kanji
_WAGO_PREFIX_RE = re.compile(
    r"^(?:お|ご|ひと|ふた|み|ふじ|あい|みず|かざ|くち|くず|おり|わき|か(?=[国月所年条]))(?=[\u4E00-\u9FFF])"
)

# Trailing native wago suffixes after a kanji
_WAGO_SUFFIX_RE = re.compile(
    r"(?<=[\u4E00-\u9FFF])(?:"
    r"ども|たち|だち|まで|もと|なか|べ|くず|あい|しよ|ところ|わざ|かたぎ|"
    r"びと|ひと|もの|ごと|こと|かた|がた|がわ|ぎみ|ころ|ごろ|ほど|ぶり|"
    r"づれ|ずれ|がけ|ぎわ|さき|した|うえ|まえ|うしろ|そば|はし|ばし|かげ|"
    r"ぐち|くち|みち|すじ|やま|かわ|うみ|まち|むら|じま|しま|ざき|だに|たに|ざわ|さわ|はら|ばら|"
    r"づくり|づかい|つかい|もち|ぬし|いり|だし|たて|かけ|つけ|こみ|ぬき|わけ|おり|うり|かい|とり|ぎり|きり"
    r")$"
)


def _is_hira(ch: str) -> bool:
    return bool(ch) and "\u3041" <= ch <= "\u3096"


def split_mazegaki_pretoken(text: str) -> list[tuple[str, tuple[str, ...] | None]]:
    """Split `text` into `(chunk, candidates_or_none)` around safe 2+-hiragana Layer-1 matches.

    Guarantees `"".join(chunk for chunk, _ in result) == text` losslessly.
    Meta-linguistic quoted mentions (`交ぜ書きの「改ざん」`) are preserved untouched as `(matched,)`.
    """
    n = len(text)
    if n < _MIN_PRETOKEN_LEN or not (_KANJI_RE.search(text) and _HIRA_CHAR_RE.search(text)):
        return [(text, None)] if text else []

    by_p2 = _PRETOKEN_BY_PREFIX2
    out: list[tuple[str, tuple[str, ...] | None]] = []
    pos = 0
    i = 0
    limit = n - _MIN_PRETOKEN_LEN + 1
    while i < limit:
        cands = by_p2.get(text[i : i + 2])
        if cands is not None:
            matched: str | None = None
            for k in cands:
                if text.startswith(k, i):
                    matched = k
                    break
            if matched is not None:
                end = i + len(matched)
                if i > pos:
                    out.append((text[pos:i], None))
                if is_meta_mazegaki_quote(text, i, end):
                    out.append((matched, (matched,)))
                elif matched in MAZEGAKI_AMBIGUOUS_MAP:
                    out.append((matched, MAZEGAKI_AMBIGUOUS_MAP[matched]))
                else:
                    out.append((matched, (MAZEGAKI_SEIIJI_MAP[matched],)))
                i = end
                pos = i
                continue
        i += 1
    if not out:
        return [(text, None)]
    if pos < n:
        out.append((text[pos:], None))
    return out


def match_mazegaki_stream(morphemes: list, i: int) -> tuple[int, str, str] | None:
    """Try longest-first Layer-1 match across `morphemes[i : i + k]` (k = 4..1).

    Returns `(span_len, source_text, seiji_text)` or `None`.
    Matches strictly on Sudachi token boundaries (so `書き損じる`, `流行り病`,
    `防ぐ犯罪`, `あと殺す`, `強い縮小` can never match partially) and applies
    grammatical guards for multi-token splits.
    """
    n = len(morphemes)
    prev_tok = morphemes[i - 1] if i > 0 else None

    max_k = min(_MAX_MAZEGAKI_TOKENS, n - i)
    for k in range(max_k, 0, -1):
        cand = "".join(morphemes[i + j].surface() for j in range(k))
        seiji = MAZEGAKI_SEIIJI_MAP.get(cand)
        if seiji is None:
            continue

        # Extra grammatical guards for multi-token splits starting with 1-char hiragana
        if k >= 2 and _is_hira(cand[0]) and not _is_hira(cand[1]):
            first_pos0 = morphemes[i].part_of_speech()[0]
            # Never merge particle `と` + `殺` (real `と殺` is tokenized as 1 noun token)
            if first_pos0 == "助詞":
                continue
            # Never merge pronoun + `ら` + `列` (e.g. `彼ら列をなす`)
            if (
                cand == "ら列"
                and prev_tok is not None
                and prev_tok.part_of_speech()[0] == "代名詞"
            ):
                continue

        return k, cand, seiji
    return None


def restore_mazegaki_subcompound(
    tok,
    convert_kanji_fn: Callable[[str], str],
    kakikae_map: dict[str, str],
) -> str | None:
    """Layer-1 sub-compound match inside a single `名詞`/`形状詞` token (e.g. `データ改ざん`, `脳梗そく`).

    Returns the fully 正字-converted token string if a valid Layer-1 sub-compound matched,
    or `None` otherwise.
    """
    surf = tok.surface()
    pos0 = tok.part_of_speech()[0]
    if pos0 not in ("名詞", "形状詞"):
        return None
    if not (_KANJI_RE.search(surf) and _HIRA_CHAR_RE.search(surf)):
        return None

    n = len(surf)
    by_p2 = _MAZEGAKI_BY_PREFIX2
    cand_ranked: list[tuple[int, str]] = []
    seen_p2: set[str] = set()
    for i in range(n - 1):
        p2 = surf[i : i + 2]
        if p2 not in seen_p2:
            seen_p2.add(p2)
            ks = by_p2.get(p2)
            if ks is not None:
                cand_ranked.extend(ks)
    if not cand_ranked:
        return None
    if len(cand_ranked) > 1:
        cand_ranked.sort(key=lambda item: item[0])

    replacements: list[tuple[int, int, str]] = []
    occupied = [False] * n

    for _, key in cand_ranked:
        klen = len(key)
        if klen >= n or key not in surf:
            continue
        # Guard 1-hiragana-initial 2-char keys inside compound nouns (avoid `書き損じ` etc.):
        # require either start of token OR at least 2 preceding kanji characters (e.g. `名誉き損`)
        one_hira_prefix = _is_hira(key[0]) and len(key) >= 2 and not _is_hira(key[1])
        start = 0
        while True:
            idx = surf.find(key, start)
            if idx == -1:
                break
            end = idx + klen
            if not any(occupied[idx:end]):
                # Intra-token hiragana boundary guards (do NOT block adjacent particles outside token!)
                left_ch = surf[idx - 1] if idx > 0 else ""
                right_ch = surf[end] if end < n else ""
                left_ok = not (_is_hira(key[0]) and _is_hira(left_ch))
                right_ok = not (_is_hira(key[-1]) and _is_hira(right_ch))
                prefix_ok = (not one_hira_prefix) or idx == 0 or (
                    idx >= 2 and all(_KANJI_RE.match(c) for c in surf[idx - 2 : idx])
                )
                if left_ok and right_ok and prefix_ok:
                    replacements.append((idx, end, MAZEGAKI_SEIIJI_MAP[key]))
                    for j in range(idx, end):
                        occupied[j] = True
            start = idx + 1

    if not replacements:
        return None

    replacements.sort(key=lambda r: r[0])
    out_parts: list[str] = []
    cursor = 0
    for idx, end, seiji in replacements:
        if idx > cursor:
            seg = surf[cursor:idx]
            out_parts.append(kakikae_map.get(seg, convert_kanji_fn(seg)))
        out_parts.append(seiji)
        cursor = end
    if cursor < n:
        seg = surf[cursor:]
        out_parts.append(kakikae_map.get(seg, convert_kanji_fn(seg)))
    return "".join(out_parts)


def restore_mazegaki_auto(
    tok,
    convert_kanji_fn: Callable[[str], str],
    kakikae_map: dict[str, str],
) -> str | None:
    """Layer-2 automatic Sudachi `normalized_form()` fallback for unseen Sino-Japanese 交ぜ書き."""
    surf = tok.surface()
    pos0 = tok.part_of_speech()[0]
    if pos0 not in ("名詞", "形状詞"):
        return None
    if surf in MAZEGAKI_WAGO_BLOCKLIST:
        return None
    if not (_KANJI_RE.search(surf) and _HIRA_CHAR_RE.search(surf)):
        return None

    nf = tok.normalized_form()
    if not _PURE_KANJI_NO_ODORI_RE.match(nf):
        return None
    # Must genuinely restore >= 1 kanji (blocks okurigana stripping like 祭り->祭, 隣り->隣)
    if len(_KANJI_RE.findall(nf)) <= len(_KANJI_RE.findall(surf)):
        return None
    if _WAGO_PREFIX_RE.search(surf) or _WAGO_SUFFIX_RE.search(surf):
        return None

    if nf in kakikae_map:
        return kakikae_map[nf]
    return convert_kanji_fn(nf)
