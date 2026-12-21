"""Morphology-aware Symbolic Converter & Ambiguity Lattice Builder.

Uses SudachiPy (`sudachidict-full`) + our fused Master Lexicon (`master_lexicon.sqlite`
and `master_kanji_tables.json`) to:
1. Convert Modern Japanese -> canonical 正字・正仮名 (symbolic baseline).
2. Build a per-sentence Ambiguity Lattice (`list[LatticeSpan]`) where unambiguous
   spans have 1 candidate and context-ambiguous spans enumerate all valid
   historical orthography candidates — ready for neural disambiguation and
   lattice-constrained decoding (`llguidance` / `xgrammar`).
"""

from __future__ import annotations

import json
import re
import sqlite3
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from sudachipy import Dictionary, SplitMode

from seiji_seikana.orthography.kanji_tables import (
    KAKIKAE_ENTRIES,
    SHIN_TO_SEI_AMBIGUOUS,
    SHIN_TO_SEI_UNAMBIGUOUS,
)
from seiji_seikana.orthography.mazegaki import (
    is_meta_mazegaki_quote,
    match_mazegaki_stream,
    restore_mazegaki_auto,
    restore_mazegaki_subcompound,
    split_mazegaki_pretoken,
)
from seiji_seikana.orthography.profile import (
    PROFILE_STANDARD,
    JionMode,
    KakikaeMode,
    MazegakiMode,
    OrthographyProfile,
    YouMode,
)
from seiji_seikana.orthography.projections import apply_projections

REPO_ROOT = Path(__file__).resolve().parents[3]
PROC_DIR = REPO_ROOT / "data" / "processed"
MASTER_KANJI_JSON = PROC_DIR / "master_kanji_tables.json"
MASTER_LEXICON_DB = PROC_DIR / "master_lexicon.sqlite"

_HIRAGANA_RE = re.compile(r"^[ぁ-んー]+$")
_HAS_KANJI_RE = re.compile(r"[\u4E00-\u9FFF]")

# Map o-row -> a-row for 五段 volitional (-ou -> -au)
_O_TO_A: dict[str, str] = {
    "こ": "か",
    "ご": "が",
    "そ": "さ",
    "ぞ": "ざ",
    "と": "た",
    "ど": "だ",
    "の": "な",
    "ぼ": "ば",
    "も": "ま",
    "ろ": "ら",
}

# Known lexical 1-to-many kanji compound disambiguations (used by symbolic baseline
# AND to prioritize top candidate in lattice; neural model still sees full ambiguity when needed)
# Two sense-dependent restorations: both go into the lattice, most common first
COMPOUND_1TON_MULTI: dict[str, tuple[str, ...]] = {
    "代弁": ("代辯", "代辨"),
    "合弁": ("合辦", "合瓣"),
    "画する": ("劃する", "畫する"),
    "画す": ("劃す", "畫す"),
    "画し": ("劃し", "畫し"),
}

COMPOUND_1TON_MAP: dict[str, str] = {
    # 弁 -> 辨 / 瓣 / 辯
    "弁当": "辨當",
    "弁別": "辨別",
    "弁済": "辨濟",
    "弁償": "辨償",
    "弁識": "辨識",
    "勘弁": "勘辨",
    "花弁": "花瓣",
    "弁膜": "瓣膜",
    "安全弁": "安全瓣",
    "弁護士": "辯護士",
    "弁護": "辯護",
    "弁論": "辯論",
    "弁解": "辯解",
    "弁明": "辯明",
    "雄弁": "雄辯",
    "能弁": "能辯",
    "多弁": "多辯",
    "大阪弁": "大阪辯",
    "関西弁": "關西辯",
    "京都弁": "京都辯",
    "答弁": "答辯",
    "詭弁": "詭辯",
    "抗弁": "抗辯",
    "熱弁": "熱辯",
    "弁舌": "辯舌",
    # 予 -> 豫 (default in compounds; standalone pronoun 予 stays 予)
    "予定": "豫定",
    "予算": "豫算",
    "予測": "豫測",
    "予想": "豫想",
    "予報": "豫報",
    "予防": "豫防",
    "予習": "豫習",
    "予備": "豫備",
    "予約": "豫約",
    "予言": "豫言",
    "猶予": "猶豫",
    # 余 -> 餘 (compounds; standalone pronoun 余 stays 余)
    "余裕": "餘裕",
    "余剰": "餘剩",
    "余暇": "餘暇",
    "余生": "餘生",
    "余韻": "餘韻",
    "余波": "餘波",
    "余地": "餘地",
    "余計": "餘計",
    "余白": "餘白",
    # 芸 -> 藝 vs 芸
    "芸術": "藝術",
    "芸能": "藝能",
    "文芸": "文藝",
    "園芸": "園藝",
    "工芸": "工藝",
    "学芸": "學藝",
    "芸香": "芸香",
    # 台 -> 臺 vs 台
    "舞台": "舞臺",
    "台北": "臺北",
    "台湾": "臺灣",
    "台所": "臺所",
    "灯台": "燈臺",
    "台本": "臺本",
    "台詞": "臺詞",
    "仙台": "仙臺",
    "天台宗": "天台宗",
    "天台": "天台",
    "台覧": "台覽",
    "台臨": "台臨",
    "台命": "台命",
    # 缶 -> 罐 vs 缶
    "缶詰": "罐詰",
    "製缶": "製罐",
    "空き缶": "空き罐",
    "瓦缶": "瓦缶",
    # 欠 -> 缺 vs 欠
    "欠点": "缺點",
    "欠陥": "缺陷",
    "欠席": "缺席",
    "欠乏": "缺乏",
    "欠如": "缺如",
    "欠員": "缺員",
    "欠伸": "欠伸",
    # 辺 -> 邊
    "辺境": "邊境",
    "周辺": "周邊",
    "海辺": "海邊",
    "浜辺": "濱邊",
    "川辺": "川邊",
    "水辺": "水邊",
    "身辺": "身邊",
    "渡辺": "渡邊",
    # 万 -> 萬
    "万円": "萬圓",
    "一万": "一萬",
    "万年": "萬年",
    "万歳": "萬歲",
    "万能": "萬能",
    "万葉": "萬葉",
    "万一": "萬一",
    # 台 (fallback under KAKIKAE:OFF; STANDARD/STRICT maps 台風->颱風 first via kakikae_map)
    "台風": "臺風",
    # 糸 -> 絲 (Sino-Japanese / textile compounds)
    "製糸": "製絲",
    "生糸": "生絲",
    "蚕糸": "蠶絲",
    "毛糸": "毛絲",
    "絹糸": "絹絲",
    "紡糸": "紡絲",
    "綿糸": "綿絲",
    "糸瓜": "絲瓜",
    # More 1-to-N compounds and identity guards (right side = left side: the glyph must NOT change)
    "弁慶": "辨慶",
    "弁天": "辨天",
    "弁財天": "辨財天",
    "弁才天": "辯才天",
    "思弁": "思辨",
    "自弁": "自辨",
    "支弁": "支辨",
    "弁理": "辨理",
    "弁証法": "辯證法",
    "弁証": "辯證",
    "弁士": "辯士",
    "弁疏": "辯疏",
    "弁駁": "辯駁",
    "弁難": "辯難",
    "弁才": "辯才",
    "通弁": "通辯",
    "達弁": "達辯",
    "訥弁": "訥辯",
    "強弁": "強辯",
    "駄弁": "駄辯",
    "陳弁": "陳辯",
    "弁髪": "辮髮",
    "弁韓": "弁韓",
    "武弁": "武弁",
    "爵弁": "爵弁",
    "皮弁": "皮弁",
    "韋弁": "韋弁",
    "冕弁": "冕弁",
    "弁冕": "弁冕",
    "弁服": "弁服",
    "弁冠": "弁冠",
    "弁髦": "弁髦",
    "合弁会社": "合辦會社",
    "合弁企業": "合辦企業",
    "合弁事業": "合辦事業",
    "合弁花": "合瓣花",
    "離弁花": "離瓣花",
    "買弁": "買辦",
    "単弁": "單瓣",
    "複弁": "複瓣",
    "重弁": "重瓣",
    "三尖弁": "三尖瓣",
    "僧帽弁": "僧帽瓣",
    "弁置換": "瓣置換",
    "弁形成": "瓣形成",
    "弁輪": "瓣輪",
    "生体弁": "生體瓣",
    "機械弁": "機械瓣",
    "房室弁": "房室瓣",
    "動脈弁": "動脈瓣",
    "半月弁": "半月瓣",
    "逆止弁": "逆止瓣",
    "減圧弁": "減壓瓣",
    "電磁弁": "電磁瓣",
    "排気弁": "排氣瓣",
    "吸気弁": "吸氣瓣",
    "吸入弁": "吸入瓣",
    "空気弁": "空氣瓣",
    "調整弁": "調整瓣",
    "人工弁": "人工瓣",
    "東京弁": "東京辯",
    "東北弁": "東北辯",
    "名古屋弁": "名古屋辯",
    "広島弁": "廣島辯",
    "博多弁": "博多辯",
    "津軽弁": "津輕辯",
    "江戸弁": "江戸辯",
    "神戸弁": "神戸辯",
    "九州弁": "九州辯",
    "土佐弁": "土佐辯",
    "河内弁": "河內辯",
    "計画": "計畫",
    "映画": "映畫",
    "参画": "參畫",
    "字画": "字畫",
    "画期": "劃期",
    "画定": "劃定",
    "画時代": "劃時代",
    "画する": "劃する",
    "画した": "劃した",
    "画し": "劃し",
    "画す": "劃す",
    "区画整理": "區劃整理",
    "天台山": "天台山",
    "台州": "台州",
    "台密": "台密",
    "台嶺": "台嶺",
    "貴台": "貴台",
    "尊台": "尊台",
    "台翰": "台翰",
    "台閣": "臺閣",
    "欠缺": "欠缺",
    "大欠伸": "大欠伸",
    "生欠伸": "生欠伸",
    "薬缶": "藥罐",
    "汽缶": "汽罐",
    "芸亭": "芸亭",
    "芸草": "芸草",
    "芸閣": "芸閣",
    "余市": "余市",
    "余輩": "余輩",
    "余等": "余等",
    "磐余": "磐余",
    "予輩": "予輩",
    "予等": "予等",
    "岳父": "岳父",
    "岳母": "岳母",
    "岳飛": "岳飛",
    "岳陽": "岳陽",
    "山岳": "山嶽",
    "五岳": "五嶽",
    "広範囲": "廣範圍",
    "予知能力": "豫知能力",
    "遊園地": "遊園地",
    "確定年金": "確定年金",
    "小切手帳": "小切手帳",
    "愚連隊": "愚連隊",
}

# Exact historical stem verbs (下一段 from ハ行下二段 / ワ行下二段 / 上一段 from ダ行上二段)
HA_SHIMO2_LEMMAS: frozenset[str] = frozenset(
    {
        "教える",
        "考える",
        "答える",
        "数える",
        "支える",
        "伝える",
        "迎える",
        "捕える",
        "捉える",
        "唱える",
        "抱える",
        "備える",
        "整える",
        "鍛える",
        "控える",
        "与える",
        "添える",
        "訴える",
        "堪える",
        "耐える",
        "変える",
        "替える",
        "代える",
        "換える",
        "加える",
        "構える",
        "押さえる",
        "押える",
        "抑える",
        "携える",
        "貯える",
        "蓄える",
        "従える",
        "称える",
        "準える",
        "仕える",
        "衰える",
        "終える",
        "違える",
        "揃える",
        "叶える",
        "賄える",
        "食える",
        "喰える",
        "捕らえる",
        "引っ捕らえる",
        "捉まえる",
        "掴まえる",
        "長らえる",
        "永らえる",
        "生き長らえる",
        "存える",
        "銜える",
        "咥える",
        "邀える",
        "適える",
        "随える",
        "讃える",
        "訓える",
        "番える",
        "易える",
        "睨まえる",
        "渫える",
        "浚える",
        "類える",
        "比える",
        "踏まえる",
        "踏んまえる",
        "云える",
        "貰える",
        "震える",
        "拵える",
        "応える",
        "供える",
        "具える",
        "誂える",
        "喩える",
        "譬える",
        "湛える",
        "身構える",
        "気構える",
        "手控える",
        "憂える",
        "愁える",
        "和える",
        "交える",
        "擬える",
        "准える",
        "副える",
        "調える",
        "結わえる",
        "怺える",
        "紛える",
        "報える",
        "扣える",
        "間違える",
        # Modern ハ行五段 potential/spontaneous verbs (下一段-ア行, e.g. 思ふ -> 思へる)
        "思える",
        "言える",
        "買える",
        "使える",
        "歌える",
        "笑える",
        "払える",
        "奪える",
        "救える",
        "戦える",
        "扱える",
        "拾える",
        "雇える",
        "襲える",
        "追える",
        "問える",
        "縫える",
        "吸える",
        "酔える",
        "祝える",
        "願える",
        "狙える",
        "伺える",
        "向かえる",
        "味わえる",
        "行える",
        "通える",
        "誘える",
        "迷える",
        "補える",
        "養える",
        "失える",
        "合える",
        "会える",
        "遭える",
        "負える",
        "覆える",
        "舞える",
        "這える",
        "飼える",
        "伴える",
    }
)
WA_SHIMO2_LEMMAS: frozenset[str] = frozenset({"植える", "据える", "飢える", "餓える", "饑える"})
DA_KAMI2_LEMMAS: frozenset[str] = frozenset({"閉じる", "恥じる", "綴じる", "捩じる", "攀じる"})
# 五段-ラ行 ~わる is historically ~はる, except these roots with an original わ (compounds: see WARU_KEEP)
HA_WARU_EXCEPTIONS: frozenset[str] = frozenset(
    {"すわる", "座る", "坐る", "据わる", "うわる", "植わる", "よわる", "弱る", "わる", "割る", "ことわる", "断る", "断わる", "しわる"}
)

# High-confidence unambiguous modern-kana -> historical-kana lexical map (for wago & greetings)
DIRECT_KANA_LEXICON: dict[str, str] = {
    "ありがとう": "ありがたう",
    "おはよう": "おはやう",
    "おはようございます": "おはやうございます",
    "おめでとう": "おめでたう",
    "おめでとうございます": "おめでたうございます",
    "ちょうど": "ちゃうど",
    "ようやく": "やうやく",
    "ずいぶん": "ずゐぶん",
    "すなわち": "すなはち",
    "いわゆる": "いはゆる",
    "いわば": "いはば",
    "ほんとう": "ほんたう",
    "ほんとうに": "ほんたうに",
    "あわれ": "あはれ",
    "うわさ": "うはさ",
    "むこう": "むかう",
    "のようなもの": "のやうなもの",
    "のような": "のやうな",
    "のように": "のやうに",
    "このような": "このやうな",
    "そのような": "そのやうな",
    "あのような": "あのやうな",
    "どのような": "どのやうな",
    "このように": "このやうに",
    "そのように": "そのやうに",
    "あのように": "あのやうに",
    "どのように": "どのやうに",
    "このよう": "このやう",
    "そのよう": "そのやう",
    "あのよう": "あのやう",
    "どのよう": "どのやう",
    "たとい": "たとひ",
    "かように": "かやうに",
    "かような": "かやうな",
    "さように": "さやうに",
    "さような": "さやうな",
    "ぐずぐず": "ぐづぐづ",
    "はよう": "はやう",
    "おととい": "をととひ",
    "かえで": "かへで",
    "こわごわ": "こはごは",
    "けはい": "けはひ",
    "ゆくえ": "ゆくへ",
    "おかしな": "をかしな",
    "おかしい": "をかしい",
    "おかしく": "をかしく",
    "おかしかっ": "をかしかっ",
    "おかしけれ": "をかしけれ",
    "おかしかろ": "をかしかろ",
    "づたい": "づたひ",
    "ぎわ": "ぎは",
    "すじ": "すぢ",
    "がわり": "がはり",
    "ずまい": "ずまひ",
    "もってこい": "もってこい",
    "持ってこい": "持ってこい",
    "いままで": "いままで",
    "いまさら": "いまさら",
    "そういう": "さういふ",
    "こういう": "かういふ",
    "どういう": "どういふ",
    "なお": "なほ",
    "まず": "まづ",
    "いずれ": "いづれ",
    "みずから": "みづから",
    "おのずから": "おのづから",
    "きのう": "きのふ",
    "おおきい": "おほきい",
    "おおきな": "おほきな",
    "おおきく": "おほきく",
    "おおく": "おほく",
    "おおむね": "おほむね",
    "おおかみ": "おほかみ",
    "とおい": "とほい",
    "とおく": "とほく",
    "とおる": "とほる",
    "とおり": "とほり",
    "こおり": "こほり",
    "ほお": "ほほ",
    "もうす": "まうす",
    "もうし": "まうし",
    "もうける": "まうける",
    "ようか": "やうか",
    "とおか": "とをか",
    "おとこ": "をとこ",
    "おんな": "をんな",
    "いなか": "ゐなか",
    "こえ": "こゑ",
    "あお": "あを",
    "おどり": "をどり",
    "おどる": "をどる",
    "まいる": "まゐる",
    "まいり": "まゐり",
    "かわ": "かは",
    "まえ": "まへ",
    "いえ": "いへ",
    "におい": "にほひ",
    "めずらしい": "めづらしい",
    "めずらしく": "めづらしく",
    "はずかしい": "はづかしい",
    "しずか": "しづか",
    "とりあえず": "とりあへず",
    "あわや": "あはや",
    "ふわふわ": "ふはふは",
    "たおやか": "たをやか",
    "おずおず": "おづおづ",
    "うわのそら": "うはのそら",
    "うわの空": "うはの空",
    "うわべ": "うはべ",
    "うわぎ": "うはぎ",
    "うわき": "うはき",
    "うわごと": "うはごと",
    "うわて": "うはて",
    "ひとしお": "ひとしほ",
    "もやい": "もやひ",
    "はずみ": "はづみ",
    "いずまい": "ゐずまひ",
    "なにしおう": "なにしおふ",
    "名にしおう": "名にしおふ",
    "ちょうちょう": "てふてふ",
    "とうきょう": "とうきゃう",
    "がいこく": "ぐわいこく",
    "かがく": "くわがく",
    "けんきゅう": "けんきう",
    "しょうせつ": "せうせつ",
}

# Known kana-only homograph ambiguity sets (for lattice construction!)
KANA_HOMOGRAPH_CANDIDATES: dict[str, tuple[str, ...]] = {
    "いる": ("ゐる", "いる"),
    "いた": ("ゐた", "いた"),
    "いて": ("ゐて", "いて"),
    "いない": ("ゐない", "いない"),
    "います": ("ゐます", "います"),
    "じしん": ("ぢしん", "じしん"),
    "ふじ": ("ふじ", "ふぢ"),
    "こい": ("こひ", "こい"),
    "あい": ("あい", "あゐ", "あひ"),
    "みず": ("みづ", "みず"),
    "かじ": ("くわじ", "かじ", "かぢ"),
    "ようやく": ("やうやく", "えうやく"),
    "じっと": ("ぢっと", "じっと"),
    "くらい": ("くらゐ", "くらい"),
    "ぐらい": ("ぐらゐ", "ぐらい"),
    "ず": ("ず", "づ"),
    # 字音 and 和語 sets; first candidate = most frequent
    "しょう": ("しゃう", "せう", "せふ", "しょう"),
    "ちょう": ("ちゃう", "てう", "てふ", "ちょう"),
    "きょう": ("けふ", "きゃう", "けう", "きょう"),
    "みょう": ("めう", "みゃう"),
    "じょう": ("じゃう", "ぢゃう", "でふ", "でう", "ぜう", "じょう"),
    "ひょう": ("へう", "ひゃう", "ひょう"),
    "びょう": ("びゃう", "べう", "びょう"),
    "りょう": ("りゃう", "れう", "れふ", "りょう"),
    "ぎょう": ("ぎゃう", "げふ", "げう", "ぎょう"),
    "とう": ("とう", "たう", "たふ", "とふ"),
    "どう": ("どう", "だう"),
    "こう": ("かう", "くわう", "かふ", "こふ", "こう"),
    "そう": ("さう", "そふ", "そう"),
    "よう": ("やう", "えう", "えふ", "よふ", "よう", "ゑふ"),
    "ろう": ("らう", "らふ", "ろう"),
    "ほう": ("はう", "はふ", "ほふ", "ほう"),
    "ぼう": ("ぼう", "ばう", "ぼふ"),
    "ぞう": ("ざう", "ざふ", "ぞう"),
    "ごう": ("がう", "がふ", "ごふ", "ごう"),
    "のう": ("なう", "なふ", "のう"),
    "おう": ("おふ", "わう", "をう", "あふ", "あう", "おう"),
    "ゆう": ("ゆふ", "いう", "いふ", "ゆう"),
    "きゅう": ("きふ", "きう", "きゅう"),
    "しゅう": ("しう", "しふ", "しゅう"),
    "じゅう": ("じふ", "ぢゅう", "じう", "じゅう"),
    "ちゅう": ("ちゅう", "ちう"),
    "にゅう": ("にふ", "にう", "にゅう"),
    "りゅう": ("りう", "りふ", "りゅう"),
    "きゅうきゅう": ("きうきふ", "きふきふ", "きうきう", "きゅうきゅう"),
    "かい": ("かひ", "くわい", "かゐ", "かい"),
    "がい": ("がい", "ぐわい", "がひ"),
    "かん": ("かん", "くわん"),
    "がん": ("がん", "ぐわん"),
    "えん": ("ゑん", "えん"),
    "おん": ("をん", "おん"),
    "いん": ("ゐん", "いん"),
    "いし": ("いし", "ゐし"),
    "いじ": ("いぢ", "ゐぢ", "ゐじ", "いじ"),
    "いけん": ("いけん", "ゐけん"),
    "うえ": ("うへ", "うゑ"),
    "こえ": ("こゑ", "こえ"),
    "はえ": ("はへ", "はえ"),
    "まい": ("まい", "まひ"),
    "たい": ("たい", "たひ"),
    "あわ": ("あわ", "あは"),
    "あわい": ("あはひ", "あはい"),
    "あおい": ("あをい", "あふひ"),
    "おい": ("おい", "をひ", "おひ"),
    "おす": ("おす", "をす"),
    "おる": ("をる", "おる"),
    "おり": ("をり", "おり"),
    "おら": ("をら", "おら"),
    "いらない": ("いらない",),
    "くず": ("くづ", "くず"),
    "じき": ("ぢき", "じき"),
    "じしょ": ("ぢしょ", "じしょ"),
    "うじ": ("うぢ", "うじ"),
    "はじ": ("はぢ", "はじ"),
    "おおい": ("おほい", "おほひ"),
    "あるいは": ("あるいは", "あるひは"),
    "だいしょう": ("だいせう", "だいしゃう"),
    "たいしょう": ("たいしゃう", "たいせう", "たいしょう"),
    "こしょう": ("こしゃう", "こせう", "こしょう"),
    "せいちょう": ("せいちゃう", "せいてう", "せいちょう"),
    "かし": ("くわし", "かし"),
    "かいてん": ("くわいてん", "かいてん"),
    "かんせい": ("くわんせい", "かんせい"),
    "がいちゅう": ("がいちゅう", "ぐわいちゅう", "がいちう"),
}

# High-frequency modern words that MUST NOT be blindly overwritten by rare archaic
# homophones in nikkoku2 (e.g. ない[地震]=なゐ, いい[飯]=いひ, ついて=つひて, きず[木津]=きづ)
MODERN_IDENTITY_GUARD: frozenset[str] = frozenset(
    {
        "ない",
        "なく",
        "いい",
        "よい",
        "ついて",
        "きず",
        "ある",
        "なる",
        "する",
        "くる",
        "みる",
        "こと",
        "もの",
        "ため",
        "とき",
        "ところ",
        "まま",
        "ほど",
        "まだ",
        "また",
        "すぐ",
        "もう",
        "とても",
        "すべて",
        "あんな",
        "こんな",
        "そんな",
        "どんな",
    }
)


@dataclass(frozen=True)
class LatticeSpan:
    """One aligned span in the per-sentence orthographic candidate lattice."""

    source: str
    candidates: tuple[str, ...]
    reason: str = ""

    @property
    def is_ambiguous(self) -> bool:
        return len(self.candidates) > 1

    @property
    def best(self) -> str:
        return self.candidates[0]


@lru_cache(maxsize=1)
def _load_master_kanji() -> tuple[dict[str, str], dict[str, tuple[str, ...]]]:
    if MASTER_KANJI_JSON.exists():
        data = json.loads(MASTER_KANJI_JSON.read_text(encoding="utf-8"))
        one_to_one = data["shin_to_sei_1to1"]
        ambig = {k: tuple(v) for k, v in data["shin_to_sei_ambiguous"].items()}
        return one_to_one, ambig
    return dict(SHIN_TO_SEI_UNAMBIGUOUS), dict(SHIN_TO_SEI_AMBIGUOUS)


@lru_cache(maxsize=1)
def _get_tokenizer():
    return Dictionary(dict="full").tokenizer()


class MasterLexiconLookup:
    """Fast read-only SQLite lookup into master_lexicon.sqlite."""

    def __init__(self, db_path: Path = MASTER_LEXICON_DB) -> None:
        self._conn: sqlite3.Connection | None = None
        if db_path.exists():
            self._conn = sqlite3.connect(
                f"file:{db_path}?mode=ro", uri=True, check_same_thread=False
            )
        conn = self._conn

        @lru_cache(maxsize=65536)
        def _lookup_kana(modern_kana: str) -> tuple[str, ...]:
            if not conn:
                return ()
            rows = conn.execute(
                "SELECT DISTINCT rekishi_kana FROM kana_map WHERE modern_kana = ?",
                (modern_kana,),
            ).fetchall()
            return tuple(r[0] for r in rows)

        @lru_cache(maxsize=65536)
        def _lookup_surface_okuri(modern_surface: str) -> tuple[str, ...]:
            if not conn:
                return ()
            rows = conn.execute(
                "SELECT DISTINCT rekishi_surface FROM surface_okuri WHERE modern_surface = ?",
                (modern_surface,),
            ).fetchall()
            return tuple(r[0] for r in rows)

        self._lookup_kana_cached = _lookup_kana
        self._lookup_surface_okuri_cached = _lookup_surface_okuri

    def lookup_kana(self, modern_kana: str) -> tuple[str, ...]:
        return self._lookup_kana_cached(modern_kana)

    def lookup_surface_okuri(self, modern_surface: str) -> tuple[str, ...]:
        return self._lookup_surface_okuri_cached(modern_surface)


@lru_cache(maxsize=1)
def _get_lexicon() -> MasterLexiconLookup:
    return MasterLexiconLookup()


def _convert_kanji_chars(text: str, *, allow_ambig_default: bool = True) -> str:
    one_to_one, ambig = _load_master_kanji()
    out: list[str] = []
    for ch in text:
        if ch in one_to_one:
            out.append(one_to_one[ch])
        elif allow_ambig_default and ch in ambig:
            out.append(ambig[ch][0])
        else:
            out.append(ch)
    return "".join(out)


@lru_cache(maxsize=8)
def _active_kakikae_map_for_mode(mode: KakikaeMode) -> dict[str, str]:
    if mode == KakikaeMode.OFF:
        return {}
    allowed = {"standard"} if mode == KakikaeMode.STANDARD else {"standard", "strict"}
    return {
        e.modern: e.seiji
        for e in KAKIKAE_ENTRIES
        if e.tier in allowed and not e.contextual and e.modern != e.seiji
    }


def _active_kakikae_map(profile: OrthographyProfile) -> dict[str, str]:
    return _active_kakikae_map_for_mode(profile.kakikae)


@lru_cache(maxsize=8)
def _sorted_subcompound_items(mode: KakikaeMode) -> tuple[tuple[str, str], ...]:
    table = COMPOUND_1TON_MAP | _active_kakikae_map_for_mode(mode)
    return tuple(
        (k, table[k])
        for k in sorted(table.keys(), key=len, reverse=True)
        if len(k) >= 2 and len(table[k]) == len(k)
    )


YA_SHIMO2_KANJI = (
    "甘癒怯脅覚憶聞聴消越超肥凍冴冱栄映生聳絶潰費萎煮冷増殖吠吼見萌燃悶饐"  # 〜ゆ → え
)
WA_SHIMO2_KANJI = "植据飢餓饑"  # 〜う → ゑ。 the rest of 下一段-ア行 is ハ行下二段 → へ
HA4_KANJI = "思想憶言云謂買使遣洗戦闘笑違合会逢遇遭拾扱行願疑従随失習倣通迷誘歌唄謡救掬縫食喰吸構囲問追負添沿舞這酔覆養補償雇祝呪揃狙払貰伺窺敬競憩漂煩患奪庇担賄繕労慕嫌厭争匂装伴誓請乞潤賑整調飼結纏奮震狂惑向占商襲損賜給拭贖幸勢災禍類互憂"
HARU_KANJI = "終変代替換加関係拘伝携備障触交教味賑合現表顕"
WARU_KEEP = re.compile(
    r"(?:^|[すうよし]|こと|[座坐据植断弱])わる$"
)  # 座る 植わる 弱る 断る 割る keep わ
KAMI1 = {
    "強いる": "強ひる",
    "誣いる": "誣ひる",
    "しいる": "しひる",
    "用いる": "用ゐる",
    "率いる": "率ゐる",
    "もちいる": "もちゐる",
    "ひきいる": "ひきゐる",
}
FIXED = {
    "さようなら": "さやうなら",
    "ちいさな": "ちひさな",
    "といえども": "といへども",
    "言わば": "言はば",
    "いえ": "いえ",
    "いいえ": "いいえ",
}
HOMOPHONE_VERBS = {
    "おす",
    "おく",
    "おつ",
    "おどす",
    "える",
    "はえる",
    "さえる",
    "たえる",
}  # identity first, rare をす/ゑる/たへる second

# Daijirin4-verified 100% unambiguous kana verbs/adjectives (ZERO modern-identity homophones):
# Emit their exact historical stem directly without injecting a modern fallback candidate.
UNAMBIGUOUS_KANA_LEMMAS: dict[str, str] = {
    "おかしい": "をかしい",
    "まつわる": "まつはる",
    "おさまる": "をさまる",
    "さわる": "さはる",
    "はずむ": "はづむ",
    "いかがわしい": "いかがはしい",
    "いまわしい": "いまはしい",
    "ふさわしい": "ふさはしい",
    "くるおしい": "くるほしい",
    "いとおしい": "いとほしい",
    "いとおしむ": "いとほしむ",
    "とらわれる": "とらはれる",
    "あえる": "あへる",
    "ほうる": "はふる",
    "うしなう": "うしなふ",
    "つかまえる": "つかまへる",
    "しずもる": "しづもる",
    "かわる": "かはる",
    "みずみずしい": "みづみづしい",
    "めずらしい": "めづらしい",
    "はずかしい": "はづかしい",
    "あわれむ": "あはれむ",
    "おどる": "をどる",
    "おがむ": "をがむ",
    "おわる": "をはる",
    "おしえる": "をしへる",
    "おしむ": "をしむ",
    "とおる": "とほる",
    "こおる": "こほる",
    "おおきい": "おほきい",
    "とおい": "とほい",
    "ちいさい": "ちひさい",
    "あやうい": "あやふい",
    "かわいい": "かはいい",
    "よみがえる": "よみがへる",
    "くわわる": "くははる",
    "そなわる": "そなはる",
    "つたわる": "つたはる",
    "おそわる": "をそはる",
    "たずさわる": "たづさはる",
    "かかわる": "かかはる",
    "まじわる": "まじはる",
    "たまわる": "たまはる",
    "よこたわる": "よこたはる",
    "もうける": "まうける",
    "おおいかぶさる": "おほひかぶさる",
    "おおいかぶせる": "おほひかぶせる",
    "さえぎる": "さへぎる",
}


def _row(k: str) -> str:
    return "え" if k in YA_SHIMO2_KANJI else "ゑ" if k in WA_SHIMO2_KANJI else "へ"


_OKURI_JI_RE = re.compile(r"([閉綴恥捩捻攀怖])じ")
_OKURI_I_RE = re.compile(r"(伝|向か|[計語]ら|損な)い")
_OKURI_WA_I_RE = re.compile(r"([味賑])わい")
_OKURI_HA4_I_RE = re.compile(rf"([{HA4_KANJI}])い")
_OKURI_HA4_HARU_WA_RE = re.compile(rf"([{HA4_KANJI}{HARU_KANJI}])わ")
_OKURI_E_RE = re.compile(r"([一-龥])え(?!い)")
_OKURI_MID_E_RE = re.compile(r"([一-龥])([ぁ-ん]{0,2}[さらたまがぞか])え(?!い)")

_HIST_YAU_RE = re.compile(r"(?<=[きしちにひみりぎじぢび])[やゆよ]")
_HIST_SMALL_Y_RE = re.compile(r"[ゃゅょ]")
_HIST_BARE_RE = re.compile(r"[ぁ-んー─（）\s]")
_HIST_SPLIT_RE = re.compile(r"[・,、]")

_DEVERBAL_GAI_RE = re.compile(r"(?<=[きりぎみびちしえけせてべめれ])がい$")
_KANA_PREFIX_RE = re.compile(r"[ぁ-ん]{2,}(?=[一-龥])")
_GODAN_WA_COMP_RE = re.compile(
    r"([思言買使洗戰笑違合會拾扱問追歌救願迷通])い(?=合|合ふ|合ひ|合は|出|込|返|正|掛|続|續)"
)
_HA_SHIMO2_I_RE = re.compile(r"([言思買使洗戰笑違合會拾扱問追歌救願迷通吸拂這])い")
_COMP_HA_VERB_CHECK_RE = re.compile(r"[思言買使洗戦笑違合会拾扱問追歌救願迷通吸払這云]い")
_COMP_HA_VERB_SUB_RE = re.compile(r"([思言買使洗戰笑違合會拾扱問追歌救願迷通吸拂這云])い")


def _okuri_row_sub(m: re.Match[str]) -> str:
    return m[1] + _row(m[1])


def _okuri_mid_row_sub(m: re.Match[str]) -> str:
    return m[1] + m[2] + _row(m[1])


def _okuri(s: str) -> str:
    """Okurigana after kanji: 言い争う→言ひ争う, 植え替え→植ゑ替へ, 押さえ→押さへ, 聞こえ→聞こえ."""
    s = _OKURI_JI_RE.sub(r"\1ぢ", s).replace("紛らわ", "紛らは")
    s = _OKURI_I_RE.sub(r"\1ひ", s)
    s = _OKURI_HA4_I_RE.sub(r"\1ひ", _OKURI_WA_I_RE.sub(r"\1はひ", s))
    s = _OKURI_HA4_HARU_WA_RE.sub(r"\1は", s)
    s = _OKURI_E_RE.sub(_okuri_row_sub, s)
    return _OKURI_MID_E_RE.sub(_okuri_mid_row_sub, s)


def _ha4(stem: str, tail: str, nxt: str) -> str:
    """ハ行四段 ending; ウ音便 (思うて, 問うた) keeps う."""
    if tail == "う" and nxt in ("て", "た", "たり", "ても", "ては"):
        return stem + tail
    return stem + {"わ": "は", "い": "ひ", "う": "ふ", "え": "へ", "おう": "はう"}.get(tail, tail)


def _hist_yau_sub(m: re.Match[str]) -> str:
    return "ゃゅょ"["やゆよ".index(m[0])]


@lru_cache(maxsize=65536)
def _hist(
    kana: str, norm: str, okuri: str = ""
) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    """kana_map in canonical spelling (small ゃゅょ, large くわ): (headword match, unique in 大辞林, all)."""
    conn = _get_lexicon()._conn
    rows = (
        conn.execute(
            "SELECT rekishi_kana, headwords, source FROM kana_map WHERE modern_kana = ?", (kana,)
        ).fetchall()
        if conn
        else []
    )
    has_small_y = bool(_HIST_SMALL_Y_RE.search(kana))

    def canon(r: str) -> str:
        r = r.replace("くゎ", "くわ").replace("ぐゎ", "ぐわ")
        return _HIST_YAU_RE.sub(_hist_yau_sub, r) if has_small_y else r

    def bare(x: str) -> str:
        return _HIST_BARE_RE.sub("", x)

    n = bare(norm)
    okuri_stripped = okuri.strip("*")
    hit = {
        canon(r): 0
        for r, h, _ in rows
        if any(
            b and (n == b or okuri == "*" and n.startswith(b))
            for b in map(bare, _HIST_SPLIT_RE.split(h))
        )
    }
    uniq = {canon(r): 0 for r, h, src in rows if src == "daijirin4" and okuri_stripped in h}
    return (
        tuple(hit),
        tuple(uniq) if len(uniq) == 1 else (),
        tuple({canon(r): 0 for r, *_ in rows}),
    )


def _classical_span(tok, next_tok) -> LatticeSpan | None:
    s, lem, norm, p = (
        tok.surface(),
        tok.dictionary_form(),
        tok.normalized_form(),
        tok.part_of_speech(),
    )
    p0, ct, cf, nxt = p[0], p[4], p[5], next_tok.surface() if next_tok is not None else ""
    kana, K, homo = (
        bool(_HIRAGANA_RE.match(s)),
        _convert_kanji_chars,
        KANA_HOMOGRAPH_CANDIDATES.get(s, ()),
    )
    span = lambda why, *c: LatticeSpan(s, tuple(dict.fromkeys(c)), why)
    if s in FIXED and (s != "いえ" or p0 == "感動詞"):
        return span("fixed", FIXED[s])
    if p0 == "接続詞" and s == "しかし":
        return span("identity", "しかし")
    if p0 == "代名詞" and s == "なんじ":
        return span("nanji_bungo", "なんぢ")
    if p0 == "副詞" and s == "ひとえに":
        return span("adv_hitohe", "ひとへに")
    if s == "一そう":
        return span("issou_homograph", "一そう", "一さう")
    if p0 == "副詞" and s in ("宜しゅう", "よろしゅう"):
        return span("adj_uonbin", s[:-3] + "しう")
    if p0 == "動詞" and lem in ("酬う", "報う", "酬いる", "報いる") and s.startswith(("酬い", "報い")):
        # ヤ行上二段 報ゆ/酬ゆ -> historical 報い/酬い (NEVER 報ひ/酬ひ; Sudachi mis-tags as 五段-ワア行)
        return span("verb_muku_ya", K(s))
    if s == "がよい":
        return span("identity", "がよい")
    if (p0 == "動詞" and lem == "はいる" and s.startswith("はい")) or (
        s == "はい" and nxt.startswith("っ")
    ):
        if s == "はいろう":
            return span("verb_hahiru", "はひらう")
        return span("verb_hahiru", "はひ" + s[2:])
    if p0 == "形容詞" and cf == "連用形-ウ音便":
        # Classical/literary adjective ウ音便:
        # 1) シク活用 〜しゅう -> 〜しう (さびしゅう->さびしう, 美しゅう->美しう, よろしゅう->よろしう)
        if s.endswith("しゅう"):
            return span("adj_uonbin", K(_okuri(s[:-3]) + "しう"))
        # 2) ク活用 a-row + い -> o-row + う -> a-row + う (はよう->はやう, たこう->たかう, なごう->ながう)
        if len(s) >= 2 and s.endswith("う"):
            a_ch = "や" if s[-2] == "よ" else _O_TO_A.get(s[-2], "")
            if a_ch and lem.endswith(a_ch + "い"):
                return span("adj_uonbin", K(_okuri(s[:-2]) + a_ch + "う"))
        # 3) Keep pure ウ音便 (浅う->淺う, 高う->高う) and never let lexicon_okuri turn う into ふ
        return span("adj_uonbin", K(_okuri(s)))
    if p0 == "感動詞" and s == "のう":
        return span("interj_nau", "なう")
    if p0 == "感動詞" and s == "おお":
        return span("interj_wowo", "をを", "おお")
    if p0 == "助詞" and s == "のう" and nxt in ("", "。", "！", "？", "」", "』", "、"):
        return span("particle_nau", "なう")
    if s == "じゃが" and nxt in ("、", "。"):
        return span("conj_dyaga", "ぢゃが")
    if p0 == "動詞" and lem == "おる" and s == "おり" and nxt.startswith(("た", "て", "ない", "ぬ", "ず", "る", "れ")):
        # 降りた/降りて/降りない is 上一段 降りる (おり), NEVER 五段 居る (をり -> おった/おって)
        return span("verb_oriru_guard", "おり")
    if p0 == "動詞" and s == "移ろう" and nxt == "と":
        # 移ろうとする / 移ろうとしている is 移る volitional (移らう), not 移ろふ
        return span("volitional_utsurau", "移らう")
    if p0 == "形状詞" and s in ("露わ", "現わ", "表わ"):
        return span("adjv_ha", K(s[:-1] + "は"))
    if s in ("住い", "行くえ", "行え", "一きわ", "一しお", "終い", "値い", "嗽い", "工合い", "横あい", "手ざわり", "間にあわせ", "青あお", "あいの手", "あい染め"):
        fixed_mixed = {
            "住い": "住ひ",
            "行くえ": "行くへ",
            "行え": "行へ",
            "一きわ": "一きは",
            "一しお": "一しほ",
            "終い": "終ひ",
            "値い": "値ひ",
            "嗽い": "嗽ひ",
            "工合い": "工合ひ",
            "横あい": "橫あひ",
            "手ざわり": "手ざはり",
            "間にあわせ": "間にあはせ",
            "青あお": "青あを",
            "あいの手": "あひの手",
            "あい染め": "あゐ染め",
        }
        return span("fixed_mixed_noun", K(fixed_mixed[s]))
    # Unambiguous Daijirin4 POS-specific adverbs / nouns / interjections
    if p0 in ("名詞", "接尾辞") and s == "がわ" and norm == "側":
        return span("noun_gaha", "がは")
    if p0 == "感動詞" and s == "そうそう":
        return span("interj_sausau", "さうさう")
    if p0 == "形容詞" and lem == "狂おしい" and s.startswith("狂おし"):
        return span("adj_kuruho", K("狂ほし" + s[3:]))
    if p0 == "形容詞" and lem == "愛おしい" and s.startswith("愛おし"):
        return span("adj_itoho", K("愛ほし" + s[3:]))
    if p0 == "動詞" and lem == "愛おしむ" and s.startswith("愛おし"):
        return span("verb_itoho", K("愛ほし" + s[3:]))
    if p0 == "動詞" and lem in ("捉われる", "捕われる", "囚われる") and len(s) >= 2 and s[1] == "わ":
        return span("verb_toraha", K(s[0] + "は" + s[2:]))
    if p0 == "動詞" and lem == "従く" and s == "従い" and nxt.startswith(("て", "た")):
        # Sudachi mis-lemmatizes literary 従いて (從ひて) as 五段-カ行 従く
        return span("verb_shitagahi", "從ひ")
    if p0 == "動詞" and s == "徘徊い" and nxt.startswith(("て", "た")):
        # 徘徊く (うろつく ateji) 五段-カ行 イ音便 -> keep い
        return span("verb_urotsuki_guard", "徘徊い")
    # 149:0 in Daijirin4: ALL 五段-サ行 verbs ending in わす (慣わす, 現わす, 交わす, 煩わす, 漂わす, 紛らわす, 回わす...) -> はす!
    if p0 == "動詞" and ct == "五段-サ行" and lem.endswith("わす") and "わ" in s:
        idx_w = s.rfind("わ")
        if idx_w != -1:
            pre_w = _okuri(s[:idx_w]).replace("わずら", "わづら")
            suf_w = s[idx_w + 1 :]
            if cf.startswith("意志") and suf_w == "そう":
                suf_w = "さう"
            return span("verb_ha_wasu", K(pre_w + "は" + suf_w))
    # Classical 文語下二段-ハ行 & 文語上二段-ハ行 (考うる->考ふる, 与うる->與ふる, 堪うる->堪ふる, 憂うる->憂ふる, 恋うる->戀ふる...)
    if p0 == "動詞" and ct in ("文語下二段-ハ行", "文語上二段-ハ行"):
        for _end_m, _end_h in (
            ("うれ", "ふれ"),
            ("うる", "ふる"),
            ("えよ", "へよ"),
            ("いよ", "ひよ"),
            ("う", "ふ"),
            ("え", "へ"),
            ("い", "ひ"),
        ):
            if s.endswith(_end_m):
                return span("bungo_ha_nidan", K(_okuri(s[: -len(_end_m)]) + _end_h))
    # Classical 文語上二段-ダ行 / 文語下二段-ダ行 (愧ず->愧づ, 恥ず->恥づ, 怖ず->怖づ, 出ずる->出づる, 撫ず->撫づ)
    if p0 == "動詞" and ct in ("文語上二段-ダ行", "文語下二段-ダ行") and ("ず" in s or "じ" in s):
        return span("bungo_da_nidan", K(s.replace("ず", "づ").replace("じ", "ぢ")))
    if s in ("出ずる", "出ずれ"):
        return span("bungo_da_shimo2", "出づ" + s[2:])
    # Unambiguous literary kana prefixes/stems (ちいさき->ちひさき, よみがえらす->よみがへらす)
    if s.startswith("ちいさ"):
        return span("kana_chihisa", "ちひさ" + s[3:])
    if s.startswith("よみがえ"):
        return span("kana_yomigahe", "よみがへ" + s[4:])
    # Verbal suffixes (接尾辞) with 五段-* 意志推量形 (e.g. 深刻めかそう -> 深刻めかさう)
    if (
        p0 == "接尾辞"
        and ct.startswith("五段-")
        and cf.startswith("意志")
        and len(s) >= 2
        and s[-1] == "う"
        and s[-2] in _O_TO_A
    ):
        return span("suffix_volitional", K(_okuri(s[:-2]) + _O_TO_A[s[-2]] + "う"))
    # 五段-ワア行 a-row ウ音便 (しもうて->しまうて, かくもうて->かくまうて, ふるもうて->ふるまうて, 語ろうて->語らうて, 賑おうて->賑はうて)
    if (
        p0 == "動詞"
        and ct == "五段-ワア行"
        and cf == "連用形-ウ音便"
        and len(s) >= 2
        and s.endswith("う")
        and len(lem) >= 2
    ):
        if s.endswith("おう") and lem.endswith("わう"):
            return span("ha_uonbin_arow", K(_okuri(s[:-2]) + "はう"))
        if s[-2] in _O_TO_A and lem.endswith(_O_TO_A[s[-2]] + "う"):
            return span("ha_uonbin_arow", K(_okuri(s[:-2]) + _O_TO_A[s[-2]] + "う"))
    # Daijirin4-verified unambiguous kana verbs/adjectives (no modern-identity homophone)
    if p0 in ("動詞", "形容詞") and kana and lem in UNAMBIGUOUS_KANA_LEMMAS and s.startswith(lem[:-1]):
        h_lem = UNAMBIGUOUS_KANA_LEMMAS[lem]
        tail_u = s[len(lem) - 1 :]
        if ct == "五段-ワア行":
            return span("kana_unambig_inflected", _ha4(h_lem[:-1], tail_u, nxt))
        if ct.startswith("五段-") and cf.startswith("意志") and tail_u.endswith("う") and len(tail_u) >= 2 and tail_u[-2] in _O_TO_A:
            tail_u = tail_u[:-2] + _O_TO_A[tail_u[-2]] + "う"
        return span("kana_unambig_inflected", h_lem[:-1] + tail_u)
    if p0 == "形容詞" and kana and lem == "あおい" and s.startswith("あお"):
        return span("kana_unambig_inflected", "あを" + s[2:])
    if p0 == "形容詞" and kana and lem == "おおい" and s.startswith("おお"):
        return span("kana_unambig_inflected", "おほ" + s[2:])
    if p0 == "助動詞" and ct == "五段-ワア行":  # ちゃう じゃう ちまう じまう < てしまふ
        tail = "おう" if s.endswith("おう") else s[-1]
        return span("contraction_tefu", _ha4(s[: -len(tail)], tail, nxt).replace("じ", "ぢ", 1))
    if p0 in ("助動詞", "助詞", "接続詞") and "じゃ" in s:  # じゃ じゃあ じゃん < では
        return span("contraction_dya", s.replace("じゃ", "ぢゃ"))
    if p0 == "接尾辞" and s == "じゅう":  # 世界ぢゅう
        return span("suffix_dyuu", "ぢゅう")
    if p0 == "形容詞" and s == "こい":
        return span("adj_koi", "こい", "こひ")
    if (
        (p0 == "助詞" and s in ("かい", "だい", "わい"))
        or (p0 == "副詞" and s == "どう" and nxt not in ("の", "を", "が", "へ"))
        or (
            p0 in ("動詞", "助動詞", "形容詞")
            and lem in ("おく", "とく", "くる", "くらい")
            and not cf.startswith("意志")
        )
    ):
        return span("identity", s)
    if p0 == "動詞" and ct == "五段-ラ行" and WARU_KEEP.search(lem):
        return span("waru_keep", K(s))
    if p0 in ("動詞", "形容詞") and kana:
        if (
            len(lem) < 2
            or not s.startswith(lem[:-1])
            or lem in ("いる", "ある", "する", "なる", "ない", "よい", "いい")
        ):
            return None
        tail, ha = s[len(lem) - 1 :], ct == "五段-ワア行"
        if (
            ct.startswith("五段-")
            and cf.startswith("意志")
            and not ha
            and tail.endswith("う")
            and len(tail) >= 2
            and tail[-2] in _O_TO_A
        ):
            tail = tail[:-2] + _O_TO_A[tail[-2]] + "う"
        hit, uniq, every = _hist(lem, norm, lem[-1])
        if (
            ct == "下一段-ア行" and not every
        ):  # potential もらえる < もらふ; おぼえる・きこえる have no ハ行 base
            uniq = every = [
                h[:-1] + "へる" for h in _hist(lem[:-2] + "う", "", "う")[1] if h[-1] == "ふ"
            ]
        conj = lambda hs: [
            _ha4(h[:-1], tail, nxt) if ha else h[:-1] + tail
            for h in hs
            if h[-1] == ("ふ" if ha else lem[-1])
        ]
        if ha or conj(every):
            plain = _ha4(lem[:-1], tail, nxt) if ha else lem[:-1] + tail
            return span(
                "kana_inflected",
                *conj(hit),
                *conj(() if lem in HOMOPHONE_VERBS else uniq),
                plain,
                *conj(every),
                *(homo if p0 == "形容詞" or (p0 == "動詞" and s == "よう") else ()),
            )
        return span("identity", s) if homo and lem not in ("おる", "おう", "あう") else None
    if p0 == "動詞":
        if s == "向い" and not nxt.startswith(("て", "た")):
            return span("ha_yodan", "向ひ", "向い")
        if lem in KAMI1:
            return span("kami_ichidan", K(KAMI1[lem][:-1] + s[len(lem) - 1 :]))
        if s.startswith("生い") and ct.startswith(("五段", "上二段", "文語")):  # 生ひ茂る 生ひ立つ
            return span("oi_shigeru", K("生ひ" + s[2:]))
        if ct == "下一段-ア行" and not lem.endswith("得る"):
            out_sh = _okuri(s)
            # Nominal 〜よう (譬えようもなく, 言いようがない, しようがない) is noun 様 (やう), not volitional!
            if (
                out_sh.endswith("よう")
                and nxt in ("も", "が", "の", "は", "に", "を", "で", "さえ", "すら", "だに", "なら", "次第")
            ):
                out_sh = out_sh[:-2] + "やう"
            return span("shimo2", K(out_sh))
        if s.endswith("よう") and cf.startswith("意志") and nxt in ("も", "が", "の", "は", "に", "を", "で", "さえ", "すら", "だに", "なら", "次第"):
            return span("nominal_yau", K(_okuri(s[:-2]) + "やう"))
        if ct in ("五段-ワア行", "文語四段-ハ行") and s.startswith(lem[:-1]):
            return span("ha_yodan", _ha4(K(_okuri(lem[:-1])), s[len(lem) - 1 :], nxt))
        if ct in ("五段-ワア行", "文語四段-ハ行") and s.endswith("い") and len(s) >= 2:
            return span("ha_yodan", K(_okuri(s)))
        if cf.startswith("意志"):
            if ct.startswith("五段-") and len(s) >= 2 and s[-2] in _O_TO_A and s[-1] == "う":
                out = _okuri(s[:-2]) + _O_TO_A[s[-2]] + "う"
            else:
                out = _okuri(s)
        else:
            out = _okuri(s[:-1]) + s[-1]  # 考えつく 言い出す 合わせる 表わす; final い of 拭い(て) is イ音便
        return span("compound_first", K(out)) if out != s else None
    if (
        s == "よう"
        and p0 == "形状詞"
        and p[1] == "助動詞語幹"
        and nxt in ("に", "な", "だ", "で", "、", "。", "です", "だっ", "なら", "でし")
    ):
        # Auxiliary 様 (〜のように, 〜ないよう、, 〜のようだ) is always やう; excludes noun 用を/用が
        return span("aux_yau", "やう")
    if s == "思うさま":
        return span("adverb_omofusama", "思ふさま")
    if s in ("きわまる", "きわまっ", "きわまり", "きわまれ", "きわまら") and lem == "きわまる":
        return span("kana_unambig_inflected", "きはま" + s[3:])
    if homo and p0 not in ("助動詞", "助詞"):
        hit = [h for h in _hist(s, norm)[0] if h in homo]
        keep = p0 in ("感動詞", "接頭辞") or (p0 == "副詞" and s not in ("そう", "こう"))
        return span("kana_homograph", *hit, *((s,) if keep else ()), *homo)
    if (
        p0 not in ("名詞", "代名詞", "副詞", "形状詞", "連体詞", "接続詞", "接尾辞")
        or len(s) < 2
        or s in MODERN_IDENTITY_GUARD
        or s in DIRECT_KANA_LEXICON
    ):
        return None
    if kana:
        hit, uniq, every = _hist(s, norm)
        return span("kana_noun", *hit, *(uniq if len(s) >= 3 else ()), s, *every) if every else None
    if not _HAS_KANJI_RE.search(s):
        return None
    out = _DEVERBAL_GAI_RE.sub("がひ", _okuri(s))  # 生きがひ
    out = out.replace("くず", "くづ") if "屑" in norm else out
    if out.endswith("はずれ") and _HAS_KANJI_RE.search(out[:-3]):
        out = out[:-3] + "はづれ"
    for _suf_m, _suf_h in (
        ("ぎわ", "ぎは"),
        ("すじ", "すぢ"),
        ("づたい", "づたひ"),
        ("づかい", "づかひ"),
        ("ずまい", "ずまひ"),
        ("がわり", "がはり"),
    ):
        if out.endswith(_suf_m) and _HAS_KANJI_RE.search(out[: -len(_suf_m)]):
            out = out[: -len(_suf_m)] + _suf_h
            return span("suffix_hist_noun", K(out))
    if s == "向い":
        return span("deverbal_noun", "向ひ", "向い")
    if s == "臭い" and p0 == "名詞" and tok.reading_form() == "ニオイ":
        return span("deverbal_noun", "臭ひ")
    if (run := _KANA_PREFIX_RE.match(s)) and run[0] not in (
        "ふじ",
        "あい",
        "こい",
        "みず",
    ):  # をとめ座 うを座
        if run[0] in DIRECT_KANA_LEXICON:
            return span("kana_prefix", K(DIRECT_KANA_LEXICON[run[0]] + out[len(run[0]) :]))
        hit, _, every = _hist(run[0], norm, "*")
        uniq_hit = list(dict.fromkeys(hit))
        if len(uniq_hit) == 1:
            return span("kana_prefix", K(uniq_hit[0] + out[len(run[0]) :]))
        if hit or every:
            return span("kana_prefix", *(K(h + out[len(run[0]) :]) for h in (*hit, run[0], *every)))
    return span("deverbal_noun", K(out), K(s)) if out != s and s not in COMPOUND_1TON_MAP else None


def _pair_span(ms, i: int, profile: OrthographyProfile, kmap: dict[str, str]) -> LatticeSpan | None:
    """Two-token DIRECT_KANA merge that never erases a word boundary."""
    a, b, pair = ms[i], ms[i + 1], ms[i].surface() + ms[i + 1].surface()
    pa, pb = a.part_of_speech()[0], b.part_of_speech()[0]
    if pa == "助動詞" or pb == "接頭辞":  # きれいな|お花
        return None
    jion = pair in ("ちょうちょう", "とうきょう", "がいこく", "かがく", "けんきゅう", "しょうせつ")
    whole = pair if profile.jion == JionMode.OFF and jion else DIRECT_KANA_LEXICON[pair]
    nxt = (
        ms[i + 2] if i + 2 < len(ms) else None
    )  # に|おい(て), と|おり(ました), もう|し(ない), と|おか
    if (
        pair == "ようか"
        and nxt is not None
        and nxt.surface() in ("と", "に", "の", "は", "が", "を", "から", "まで", "ごろ", "頃", "目", "間")
    ):
        return LatticeSpan("ようか", ("やうか",), "direct_kana_merged")
    if (
        pair == "とおか"
        and i > 0
        and ms[i - 1].surface() in ("と", "月", "は", "が", "に", "の", "から", "まで")
    ):
        return LatticeSpan("とおか", ("とをか",), "direct_kana_merged")
    if pair.endswith("いう") or not {pa, pb} & {"助詞", "動詞", "形容詞", "感動詞"}:
        return LatticeSpan(pair, (whole,), "direct_kana_merged")
    split = [
        x + y
        for x in _convert_token_to_span(a, None, b, profile, kmap).candidates
        for y in _convert_token_to_span(b, a, nxt, profile, kmap).candidates
    ][:6]
    first = pb == "名詞" or (i > 0 and ms[i - 1].surface() == "と")
    return LatticeSpan(
        pair, tuple(dict.fromkeys([whole, *split] if first else [*split, whole])), "kana_pair"
    )


@lru_cache(maxsize=8)
def _contextual_map_for_mode(mode: KakikaeMode) -> dict[str, tuple[str, ...]]:
    tiers = {KakikaeMode.OFF: (), KakikaeMode.STANDARD: ("standard",)}.get(
        mode, ("standard", "strict")
    )
    return COMPOUND_1TON_MULTI | {
        e.modern: (_convert_kanji_chars(e.modern), e.seiji)
        for e in KAKIKAE_ENTRIES
        if e.contextual and e.tier in tiers
    }


def _contextual_map(profile: OrthographyProfile) -> dict[str, tuple[str, ...]]:
    return _contextual_map_for_mode(profile.kakikae)


JION_KANA = re.compile(
    r"[くぐ]わ|[ゃゅょ]う|[ゐゑを]ん|ゐ[けしぢ]|(?!けふ|ゆふ|いふ|のふ|たふ[とれ])[あいえかがきぎけげさざしじせぜただちぢてでなにねはばひびへべまめやゆらりれわを][うふ]"
)


def _for_profile(
    sp: LatticeSpan, pos0: str, cform: str, profile: OrthographyProfile
) -> LatticeSpan:
    """YOU:YAU and JION:OFF for the spans built by _classical_span."""
    s, c = sp.source, sp.candidates
    if profile.you == YouMode.YAU and cform.startswith("意志") and s.endswith("よう"):
        yau = tuple(dict.fromkeys(x[:-2] + "やう" for x in c if x.endswith("よう")))
        if yau:
            c = yau
    if (
        profile.jion == JionMode.OFF
        and pos0 not in ("動詞", "助動詞", "助詞")
        and _HIRAGANA_RE.match(s)
    ):
        native = tuple(x for x in c if x in ("やう", "さう", "かう") or not JION_KANA.search(x))
        c = (*native, s, *c) if native and native[0] in ("やう", "さう", "かう") else (s, *native, *c)
    return LatticeSpan(s, tuple(dict.fromkeys(c)), sp.reason)


def _convert_token_to_span(
    tok,
    prev_tok,
    next_tok,
    profile: OrthographyProfile,
    kakikae_map: dict[str, str],
) -> LatticeSpan:
    surf = tok.surface()
    pos = tok.part_of_speech()  # (pos0, pos1, pos2, pos3, cType, cForm)
    pos0 = pos[0]
    ctype, cform = pos[4], pos[5]
    lemma = tok.dictionary_form()
    lex = _get_lexicon()
    one_to_one, ambig = _load_master_kanji()

    # 0. Non-Japanese / ASCII / digits / punctuation / pure katakana -> deterministic identity
    if not _HAS_KANJI_RE.search(surf) and not _HIRAGANA_RE.match(surf):
        return LatticeSpan(surf, (surf,), "non_ja")

    # 1. Exact or sub-compound kakikae & 1-to-many kanji compound match
    if surf in kakikae_map:
        return LatticeSpan(surf, (kakikae_map[surf],), "kakikae")
    if surf in (ctx := _contextual_map(profile)):
        return LatticeSpan(surf, ctx[surf], "contextual")
    if surf in COMPOUND_1TON_MAP:
        return LatticeSpan(surf, (COMPOUND_1TON_MAP[surf],), "compound_1toN")
    if _HAS_KANJI_RE.search(surf) and len(surf) >= 3 and pos0 != "動詞":
        # Check COMPOUND_1TON_MAP & kakikae_map sub-matches without clobbering protected 1-to-N kanji (e.g. 天台山)!
        out_chars = list(surf)
        locked = [False] * len(surf)
        matched_sub = False
        for k, v in _sorted_subcompound_items(profile.kakikae):
            if k not in surf:
                continue
            klen = len(k)
            start = 0
            while True:
                idx = surf.find(k, start)
                if idx == -1:
                    break
                if not any(locked[idx : idx + klen]):
                    for j in range(klen):
                        out_chars[idx + j] = v[j]
                        locked[idx + j] = True
                    matched_sub = True
                start = idx + klen
        if matched_sub:
            final = "".join(
                out_chars[i] if locked[i] else _convert_kanji_chars(out_chars[i])
                for i in range(len(out_chars))
            )
            return LatticeSpan(surf, (final,), "sub_compound")

    # 2b. 大文字促音 auxiliary 〜ていつた / 〜でいつた (= 〜て行った): NEVER offer bogus ゐつ
    if (
        surf == "いつ"
        and prev_tok is not None
        and prev_tok.surface() in ("て", "で")
        and next_tok is not None
        and next_tok.surface().startswith(("た", "て"))
    ):
        return LatticeSpan("いつ", ("いつ",), "verb_itta_large")

    # 3. Standalone pronoun 予 / 余
    if surf in ("予", "余") and pos0 == "代名詞":
        return LatticeSpan(surf, (surf, ambig[surf][0]), "pronoun_yo")

    # 3a. Adjective/auxiliary/suffix volitional (なかろう→なからう, よかろう→よからう, たろう→たらう, 難かろう→難からう) & 恥ず→恥づ
    if (
        pos0 in ("助動詞", "形容詞", "接尾辞")
        and cform.startswith("意志推量形")
        and len(surf) >= 2
        and surf[-1] == "う"
        and surf[-2] in _O_TO_A
    ):
        stem = _convert_kanji_chars(_okuri(surf[:-2])).replace("じゃ", "ぢゃ")
        return LatticeSpan(surf, (stem + _O_TO_A[surf[-2]] + "う",), "aux_adj_volitional")
    if "恥ず" in surf:
        return LatticeSpan(surf, (_convert_kanji_chars(surf).replace("恥ず", "恥づ"),), "hazu")

    # 3b. Closed-class rules; must run before the table lookups below
    if (
        pos0 == "接尾辞"
        and surf == "よう"
        and prev_tok is not None
        and prev_tok.part_of_speech()[0] == "動詞"
    ):
        # Deverbal nominal suffix 〜よう (つけよう, 言いよう, やりよう = 様) -> always やう
        return LatticeSpan("よう", ("やう",), "suffix_yau_nominal")
    if (
        surf == "向う"
        and pos0 == "名詞"
        and prev_tok is not None
        and prev_tok.surface() in ("に", "へ")
        and next_tok is not None
        and next_tok.surface() in ("が", "と", "て", "ば", "から", "けれど", "けれども", "。", "、", "！", "？", "」")
    ):
        # Sudachi mis-tags verb 向ふ after に/へ as noun 向う (e.g. 机に向うが -> 机に向ふが)
        return LatticeSpan("向う", ("向ふ",), "verb_mukafu_guard")
    if (
        surf in ("はいる", "はいっ", "はいら", "はいれ", "はいり")
        and lemma == "はいる"
        and prev_tok is not None
        and prev_tok.surface() in ("に", "へ")
    ):
        # After に/へ, Sudachi often glues particle は + 居る (はゐる) into single verb はいる (入る)
        return LatticeSpan(surf, ("はひ" + surf[2:], "はゐ" + surf[2:]), "ha_hiru_or_wiru")
    if (sp := _classical_span(tok, next_tok)) is not None:
        return _for_profile(sp, pos0, cform, profile)

    # 4. Particles は / へ / を / が / の / に / で / と / も / や / か / から / まで / より
    if pos0 == "助詞":
        if surf in ("は", "へ", "を", "が", "の", "に", "で", "と", "も", "や", "か", "から", "まで", "より", "ば", "て", "って", "けど", "けれど", "ので", "のに", "ながら", "だけ", "ばかり", "ほど", "など", "しか", "こそ", "でも", "ってば"):
            return LatticeSpan(surf, (surf,), "particle")
        if surf == "くらい":
            return LatticeSpan(surf, ("くらゐ", "くらい"), "particle_kurawi")
        if surf == "ぐらい":
            return LatticeSpan(surf, ("ぐらゐ", "ぐらい"), "particle_gurawi")
        if surf == "さえ":
            return LatticeSpan(surf, ("さへ",), "particle_sahe")
        if surf == "ずつ":
            return LatticeSpan(surf, ("づつ", "ずつ"), "particle_zutsu")

    # 5. Auxiliaries (助動詞): でせう / ませう / だらう / やうだ / さうだ
    if pos0 == "助動詞":
        if ctype == "助動詞-デス" and surf == "でしょう":
            return LatticeSpan(surf, ("でせう",), "aux_deseu")
        if ctype == "助動詞-マス" and surf == "ましょう":
            return LatticeSpan(surf, ("ませう",), "aux_maseu")
        if ctype == "助動詞-ダ" and surf == "だろう":
            return LatticeSpan(surf, ("だらう",), "aux_darau")
        if ctype == "助動詞-ダ" and surf == "じゃ":
            return LatticeSpan(surf, ("ぢゃ",), "aux_dya")
        if lemma == "ようだ":
            return LatticeSpan(surf, (surf.replace("よう", "やう", 1),), "aux_yauda")
        if lemma == "そうだ":
            return LatticeSpan(surf, (surf.replace("そう", "さう", 1),), "aux_sauda")
        if surf in ("た", "だ", "ない", "ます", "です", "ぬ", "ず", "れる", "られる", "せる", "させる", "たい", "らしい", "まい"):
            return LatticeSpan(surf, (surf,), "aux_fixed")

    # 6. Verbs (動詞) — exact conjugation rules!
    if pos0 == "動詞":
        # 6a. 居る (いる / おる)
        if lemma == "いる" and surf.startswith("い"):
            # Guard 1-char `い` against mis-segmented adjective/verb stems (度い, 難有い, くつついた, 働らいて)
            if surf == "い":
                nxt_s = next_tok.surface() if next_tok is not None else ""
                prev_s = prev_tok.surface() if prev_tok is not None else ""
                if not nxt_s.startswith(("て", "た", "ます", "ない", "ぬ", "ず", "まし", "よう", "やう", "ろ", "よ", "ながら", "つつ")) or prev_s.endswith(("度", "有", "っ", "つ", "ら", "し")):
                    return LatticeSpan(surf, (surf, "ゐ"), "verb_i_guarded")
            # Sudachi tags 居る as lemma='いる' (上一段) and 要る/入る as 五段-ラ行!
            if ctype.startswith("上一段"):
                rek = "ゐ" + surf[1:]
                # Still expose lattice ambiguity for bare kana いる/いた/いて
                return LatticeSpan(surf, (rek, surf), "verb_wiru")
            else:
                return LatticeSpan(surf, (surf, "ゐ" + surf[1:]), "verb_iru_godan")
        if lemma == "おる" and surf.startswith("お") and ctype == "五段-ラ行":
            # Check if 居る vs 折る (Sudachi distinguishes dictionary form or reading)
            rek = "を" + surf[1:]
            return LatticeSpan(surf, (rek, surf), "verb_woru")

        # 6b. 終わる / おわる & ALL 五段-ラ行 ~わる verbs (verified 105:1 -> ~はる in Daijirin4; sole exception: すわる)
        if lemma in ("終わる", "終る", "おわる"):
            if surf.startswith("終わ"):
                return LatticeSpan(surf, ("終は" + surf[2:],), "verb_owaru")
            if surf.startswith("おわ"):
                return LatticeSpan(surf, ("をは" + surf[2:],), "verb_owaru_kana")
        if ctype == "五段-ラ行" and lemma.endswith("わる") and lemma not in HA_WARU_EXCEPTIONS and "わ" in surf:
            sei_surf = _convert_kanji_chars(surf)
            idx = sei_surf.rfind("わ")
            if idx != -1:
                sei_surf = sei_surf[:idx] + "は" + sei_surf[idx + 1 :]
                return LatticeSpan(surf, (sei_surf,), "verb_ha_waru")

        # 6c. 五段-ワア行 (ハ行四段 origins: 思う, 言う, 買う, 使う, 洗う, 戦う, 笑う, 違う, 向かう, 味わう, 行う, 扱う, 拾う, 従う, 沿う, 酔う...)
        if ctype == "五段-ワア行":
            # Special kana verb 酔う -> ゑふ
            if lemma == "酔う" and surf == "よう":
                return LatticeSpan(surf, ("ゑふ", "よう", "やう"), "verb_wefu")
            sei_surf = _convert_kanji_chars(surf)
            # Compound verb whose first member is a ハ行四段 verb (e.g. 笑い合う -> 笑ひ合ふ)
            sei_surf = _GODAN_WA_COMP_RE.sub(r"\1ひ", sei_surf)
            # Check 味わう -> 味はふ
            if sei_surf.startswith("味わ"):
                sei_surf = "味は" + sei_surf[2:]
            if cform.startswith("意志推量形") and sei_surf.endswith("おう"):
                return LatticeSpan(surf, (sei_surf[:-2] + "はう",), "godan_wa_volitional")
            if cform.startswith("未然形") and sei_surf.endswith("わ"):
                if surf == "いわ":
                    return LatticeSpan(surf, ("いは", "いわ"), "godan_wa_mizen_kana")
                return LatticeSpan(surf, (sei_surf[:-1] + "は",), "godan_wa_mizen")
            if cform.startswith("連用形-一般") and sei_surf.endswith("い"):
                return LatticeSpan(surf, (sei_surf[:-1] + "ひ",), "godan_wa_renyou")
            if cform.startswith(("終止形", "連体形")) and sei_surf.endswith("う"):
                return LatticeSpan(surf, (sei_surf[:-1] + "ふ",), "godan_wa_shushi")
            if cform.startswith(("仮定形", "命令形")) and sei_surf.endswith("え"):
                return LatticeSpan(surf, (sei_surf[:-1] + "へ",), "godan_wa_katei")
            # 音便 (促音便: 買っ/思っ/言っ) stays canonical small っ!
            return LatticeSpan(surf, (sei_surf,), "godan_wa_other")

        # 6d. Other 五段 volitional (-ou -> -au: 行こう->行かう, 読もう->讀まう, 待とう->待たう)
        if ctype.startswith("五段-") and cform.startswith("意志推量形") and len(surf) >= 2 and surf.endswith("う"):
            penult = surf[-2]
            if penult in _O_TO_A:
                sei_stem = _convert_kanji_chars(surf[:-2])
                return LatticeSpan(surf, (sei_stem + _O_TO_A[penult] + "う",), "godan_volitional")

        # 6e. ハ行下二段 / ワ行下二段 / ダ行上二段 origins (MUST run BEFORE ichidan_you so 与えよう->與へよう!)
        if ctype == "下一段-ア行" and (
            lemma in HA_SHIMO2_LEMMAS
            or any(lemma.endswith(x) for x in ("換える", "替える", "変える", "考える", "与える", "教える", "答える", "終える", "伝える", "加える"))
        ):
            sei_surf = _convert_kanji_chars(surf)
            sei_surf = _HA_SHIMO2_I_RE.sub(r"\1ひ", sei_surf)
            if sei_surf.startswith("味わ"):
                sei_surf = "味は" + sei_surf[2:]
            idx = sei_surf.rfind("え")
            if idx != -1:
                sei_surf = sei_surf[:idx] + "へ" + sei_surf[idx + 1 :]
            if cform.startswith("意志推量形") and sei_surf.endswith("よう") and profile.you == YouMode.YAU:
                return LatticeSpan(surf, (sei_surf[:-2] + "やう",), "ha_shimo2_you")
            return LatticeSpan(surf, (sei_surf,), "ha_shimo2")

        if lemma in WA_SHIMO2_LEMMAS:
            sei_surf = _convert_kanji_chars(surf)
            idx = sei_surf.rfind("え")
            if idx != -1:
                sei_surf = sei_surf[:idx] + "ゑ" + sei_surf[idx + 1 :]
            return LatticeSpan(surf, (sei_surf,), "wa_shimo2")

        if lemma in DA_KAMI2_LEMMAS or lemma in ("怖じる",):
            sei_surf = _convert_kanji_chars(surf)
            idx = sei_surf.rfind("じ")
            if idx != -1:
                sei_surf = sei_surf[:idx] + "ぢ" + sei_surf[idx + 1 :]
            return LatticeSpan(surf, (sei_surf,), "da_kami2")

        # 6f. 一段 / カ変 / サ変 volitional (食べよう / 来よう / しよう)
        if cform.startswith("意志推量形") and surf.endswith("よう"):
            sei_stem = _convert_kanji_chars(surf[:-2])
            if profile.you == YouMode.YAU:
                return LatticeSpan(surf, (sei_stem + "やう",), "ichidan_you_yau")
            return LatticeSpan(surf, (sei_stem + "よう",), "ichidan_you_conservative")

        # 6f-2. Compound verbs whose first member is a ハ行四段 verb (e.g. 問い正し -> 問ひ正し) or まわ/合わ
        if _COMP_HA_VERB_CHECK_RE.search(surf) or any(sub in surf for sub in ("まわ", "合わ")):
            sei_surf = _convert_kanji_chars(surf)
            sei_surf = _COMP_HA_VERB_SUB_RE.sub(r"\1ひ", sei_surf)
            sei_surf = sei_surf.replace("まわ", "まは").replace("合わ", "合は")
            return LatticeSpan(surf, (sei_surf, _convert_kanji_chars(surf)), "compound_ha_verb")

        # 6g. General kana-written verb lookup (e.g. おどる -> をどる, まいる -> まゐる, とおる -> とほる, もうす -> まうす)
        if surf in DIRECT_KANA_LEXICON:
            return LatticeSpan(surf, (DIRECT_KANA_LEXICON[surf],), "direct_kana_verb")

    # 7. Adjectives (形容詞) & special okurigana (恥ずかしい, 危うい, 〜わしい->〜はしい, 考え深い->考へ深い...)
    if pos0 in ("形容詞", "形状詞", "連体詞"):
        if surf.startswith("恥ずかし"):
            return LatticeSpan(surf, ("恥づかし" + surf[4:],), "adj_hazukashi")
        if surf.startswith("危う"):
            return LatticeSpan(surf, ("危ふ" + surf[2:],), "adj_ayaui")
        if pos0 == "形容詞" and lemma.endswith("わしい") and "わし" in surf:
            sei_surf = _convert_kanji_chars(surf).replace("わし", "はし")
            return LatticeSpan(surf, (sei_surf,), "adj_washii_hashii")
        if _HAS_KANJI_RE.search(surf) and any(
            st in surf for st in ("考え", "揃え", "教え", "答え", "備え", "迎え", "構え", "控え", "伝え", "植え", "据え")
        ):
            sei_adj = _convert_kanji_chars(_okuri(surf))
            if sei_adj != _convert_kanji_chars(surf):
                return LatticeSpan(surf, (sei_adj,), "adj_shimo2_stem")
        if surf in DIRECT_KANA_LEXICON:
            return LatticeSpan(surf, (DIRECT_KANA_LEXICON[surf],), "direct_kana_adj")

    # 8. Adverbs & fixed expressions (副詞 / 感動詞)
    if surf == "そう" and pos0 in ("副詞", "感動詞"):
        return LatticeSpan(surf, ("さう", "そふ", "そう"), "adv_sau")
    if surf == "こう" and pos0 == "副詞":
        return LatticeSpan(surf, ("かう", "こふ", "こう"), "adv_kau")
    if surf == "どう" and pos0 == "副詞":
        return LatticeSpan(surf, ("どう",), "adv_dou")
    if surf == "互い":
        return LatticeSpan(surf, ("互ひ",), "noun_tagai")
    if surf == "仮名遣い":
        return LatticeSpan(surf, ("假名遣ひ",), "noun_kanazukai")
    if surf == "笑い声":
        return LatticeSpan(surf, ("笑ひ聲",), "noun_waraigoe")
    if surf == "思い違い":
        return LatticeSpan(surf, ("思ひ違ひ",), "noun_omoichigai")

    # 9. Known kana homographs BEFORE DIRECT_KANA_LEXICON so multi-sense words (e.g. ようやく -> やうやく|えうやく)
    #    always expose ALL valid candidates in the lattice!
    if surf in KANA_HOMOGRAPH_CANDIDATES:
        return LatticeSpan(surf, KANA_HOMOGRAPH_CANDIDATES[surf], "kana_homograph")

    if surf in DIRECT_KANA_LEXICON:
        # Respect JION:OFF if this is a jion word
        if profile.jion == JionMode.OFF and surf in ("ちょうちょう", "とうきょう", "がいこく", "かがく", "けんきゅう", "しょうせつ"):
            return LatticeSpan(surf, (surf,), "jion_off")
        return LatticeSpan(surf, (DIRECT_KANA_LEXICON[surf],), "direct_kana")

    # 10. Kanji + okurigana lookup in master_lexicon.sqlite (surface_okuri) & mixed homograph/compound nouns
    if _HAS_KANJI_RE.search(surf) and any("\u3040" <= c <= "\u309F" for c in surf):
        # Mixed compound nouns starting with a homograph prefix (e.g. ふじ棚, あい染め, こい口)
        for pref, opts in (("ふじ", ("ふじ", "ふぢ")), ("あい", ("あい", "あゐ", "あひ")), ("こい", ("こい", "こひ")), ("みず", ("みづ", "みず"))):
            if surf.startswith(pref):
                rest = _convert_kanji_chars(surf[len(pref) :])
                return LatticeSpan(surf, tuple(o + rest for o in opts), "mixed_homo_prefix")
        # Mixed compound nouns containing 合わ/まわ (e.g. 隣り合わせ -> 隣り合はせ)
        if "合わ" in surf or "まわ" in surf:
            sei_s = _convert_kanji_chars(surf)
            alt_s = sei_s.replace("合わ", "合は").replace("まわ", "まは")
            return LatticeSpan(surf, (alt_s, sei_s), "mixed_ha_noun")
        # Mixed compound nouns starting with ハ行/ワ行下二段 verb stems (e.g. 備え付け->備へ付け, 据え付け->据ゑ付け)
        if pos0 == "名詞":
            for stem_m, stem_h in (
                ("備え", "備へ"),
                ("据え", "据ゑ"),
                ("植え", "植ゑ"),
                ("考え", "考へ"),
                ("答え", "答へ"),
                ("教え", "教へ"),
                ("迎え", "迎へ"),
                ("支え", "支へ"),
                ("構え", "構へ"),
                ("控え", "控へ"),
                ("伝え", "傳へ"),
                ("揃え", "揃へ"),
                ("替え", "替へ"),
                ("換え", "換へ"),
            ):
                if stem_m in surf:
                    sei_s = _convert_kanji_chars(surf).replace(_convert_kanji_chars(stem_m), stem_h)
                    return LatticeSpan(surf, (sei_s,), "noun_shimo2_stem")
        # Avoid false nikkoku2 okurigana noise on non-ha verb イ音便 (e.g. 咲いて -> 咲ひ)
        if not (pos0 == "動詞" and ctype in ("五段-カ行", "五段-ガ行", "五段-サ行")):
            hits = lex.lookup_surface_okuri(surf)
            if len(hits) == 1 and len(hits[0]) == len(surf):  # 現れ -> 現はれ would change the okurigana
                sei_hit = _convert_kanji_chars(hits[0])
                return LatticeSpan(surf, (sei_hit, _convert_kanji_chars(surf)), "lexicon_okuri")

    # 11. Pure-hiragana content words lookup in master_lexicon.sqlite (kana_map)
    #     Keep `surf` first as safe default when rare archaic homophones exist in nikkoku2;
    #     the neural model will disambiguate across all lattice candidates in context!
    if (
        _HIRAGANA_RE.match(surf)
        and surf not in MODERN_IDENTITY_GUARD
        and pos0 in ("名詞", "副詞", "形容詞", "動詞", "形状詞")
        and len(surf) >= 2
    ):
        hits = lex.lookup_kana(surf)
        if hits:
            cands = tuple(dict.fromkeys([surf, *hits]))
            return LatticeSpan(surf, cands, "lexicon_kana_ambig")

    # 12. Kanji token fallback: check if any char is in 1-to-N ambiguous set!
    if _HAS_KANJI_RE.search(surf):
        has_ambig = any(ch in ambig for ch in surf)
        if not has_ambig:
            return LatticeSpan(surf, (_convert_kanji_chars(surf),), "kanji_1to1")
        # Build cartesian candidates for 1-to-N ambiguous kanji in this token
        cands_list = [""]
        for ch in surf:
            if ch in ambig:
                opts = ambig[ch]
            elif ch in one_to_one:
                opts = (one_to_one[ch],)
            else:
                opts = (ch,)
            cands_list = [p + o for p in cands_list for o in opts]
            if len(cands_list) > 16:
                cands_list = cands_list[:16]
        return LatticeSpan(surf, tuple(cands_list), "kanji_1toN_ambig")

    return LatticeSpan(surf, (surf,), "identity")


_META_MODERN_LEFT_RE = re.compile(
    r"(?:新字体|新字|当用漢字|常用漢字|略字|俗字|簡易慣用字体|拡張新字体|現代の|現在の|戦後の|現行の)"
)
_META_OLD_LEFT_RE = re.compile(r"(?:旧字体|旧字|正字体|正字|本字|康熙字典体|本来の)(?:の|では|で|は)?$")
_META_RIGHT_DIRECT_RE = re.compile(
    r"^(?:に統合|へと統合|へ統合|にまとめ|で代用|に統一|に集約|と略され|という(?:新字体|略字|常用漢字|当用漢字))"
)
_META_RIGHT_TOPIC_RE = re.compile(r"^(?:という(?:漢)?字|の字|の漢字)?(?:は|とは|も)")
_META_RIGHT_TOPIC_BODY_RE = re.compile(
    r"(?:統合|新字体|旧字体|正字体|別字|略字|常用漢字|当用漢字|冠を表|冠を意|冠の意|異なる.{0,6}漢字|三つの漢字|複数の漢字|書き換え|まとめられ|代用|当てられ|簡略化)"
)


def _is_meta_shinjitai_mention(morphemes: list, quote_idx: int) -> bool:
    """Return True when `morphemes[quote_idx : quote_idx + 3]` is a quoted single kanji `「X」`
    used meta-linguistically to refer to the modern shinjitai glyph itself (use–mention guard).
    """
    n = len(morphemes)
    if quote_idx + 2 >= n:
        return False
    op = morphemes[quote_idx].surface()
    mid = morphemes[quote_idx + 1].surface()
    cl = morphemes[quote_idx + 2].surface()
    if (op, cl) not in (("「", "」"), ("『", "』")):
        return False
    if len(mid) != 1 or not _HAS_KANJI_RE.match(mid):
        return False

    # Collect immediate left/right text within the same sentence
    left_parts: list[str] = []
    left_len = 0
    for j in range(quote_idx - 1, -1, -1):
        s = morphemes[j].surface()
        if any(ch in s for ch in "。！？\n"):
            break
        left_parts.append(s)
        left_len += len(s)
        if left_len >= 24:
            break
    left_ctx = "".join(reversed(left_parts))

    # Never freeze if immediate left explicitly asks for classical/old form (e.g. 旧字体では「国」)
    if _META_OLD_LEFT_RE.search(left_ctx[-10:]):
        return False

    # Left context explicitly labels this glyph as modern/shinjitai (and no old-form label intervenes)
    m_mod = None
    for m_mod in _META_MODERN_LEFT_RE.finditer(left_ctx):
        pass
    if m_mod is not None:
        tail_after_mod = left_ctx[m_mod.end() :]
        if len(tail_after_mod) <= 8 and not re.search(
            r"(?:旧字体|旧字|正字体|正字|本字|康熙字典体)", tail_after_mod
        ):
            return True

    # Right context explicitly describes the quoted character as a merged/shinjitai glyph
    right_parts: list[str] = []
    right_len = 0
    for j in range(quote_idx + 3, n):
        s = morphemes[j].surface()
        if any(ch in s for ch in "。！？\n"):
            break
        right_parts.append(s)
        right_len += len(s)
        if right_len >= 40:
            break
    right_ctx = "".join(right_parts)

    if _META_RIGHT_DIRECT_RE.match(right_ctx):
        return True
    m_top = _META_RIGHT_TOPIC_RE.match(right_ctx)
    return bool(m_top is not None and _META_RIGHT_TOPIC_BODY_RE.search(right_ctx[m_top.end() :]))


def _build_lattice_chunk(
    text: str,
    profile: OrthographyProfile,
    tok,
    kakikae_map: dict[str, str],
) -> list[LatticeSpan]:
    """Tokenize and build lattice spans for one contiguous text chunk."""
    morphemes = list(tok.tokenize(text, SplitMode.C))
    spans: list[LatticeSpan] = []
    n = len(morphemes)
    i = 0
    while i < n:
        m = morphemes[i]
        # -1. Meta-linguistic shinjitai use–mention guard: keep quoted single shinjitai `「X」`
        #     untouched when discussing the modern/merged character itself (e.g. 新字体の「弁」)
        if m.surface() in ("「", "『") and _is_meta_shinjitai_mention(morphemes, i):
            spans.append(LatticeSpan(m.surface(), (m.surface(),), "quote_open"))
            mid_s = morphemes[i + 1].surface()
            spans.append(LatticeSpan(mid_s, (mid_s,), "meta_shinjitai_mention"))
            cl_s = morphemes[i + 2].surface()
            spans.append(LatticeSpan(cl_s, (cl_s,), "quote_close"))
            i += 3
            continue

        # -0.5. Meta-linguistic 交ぜ書き quote guard for 1-hiragana/token-boundary mazegaki
        #       (e.g. 交ぜ書きの「き損」という表記) when MazegakiMode.ON
        if profile.mazegaki == MazegakiMode.ON and m.surface() in ("「", "『"):
            close_q = "」" if m.surface() == "「" else "』"
            close_idx = -1
            for k in range(i + 2, min(n, i + 6)):
                if morphemes[k].surface() == close_q:
                    close_idx = k
                    break
            if close_idx != -1:
                inner_s = "".join(morphemes[j].surface() for j in range(i + 1, close_idx))
                if (
                    2 <= len(inner_s) <= 8
                    and _HAS_KANJI_RE.search(inner_s)
                    and any("\u3040" <= c <= "\u309F" for c in inner_s)
                    and is_meta_mazegaki_quote(
                        text, morphemes[i + 1].begin(), morphemes[close_idx].begin()
                    )
                ):
                    spans.append(LatticeSpan(m.surface(), (m.surface(),), "quote_open"))
                    spans.append(LatticeSpan(inner_s, (inner_s,), "meta_mazegaki_mention"))
                    spans.append(LatticeSpan(close_q, (close_q,), "quote_close"))
                    i = close_idx + 1
                    continue

        # 0. Optional 交ぜ書き (Mazegaki) -> 正字 restoration (active ONLY when MazegakiMode.ON)
        if profile.mazegaki == MazegakiMode.ON:
            mz = match_mazegaki_stream(morphemes, i)
            if mz is not None:
                mz_len, mz_src, mz_sei = mz
                spans.append(LatticeSpan(mz_src, (mz_sei,), "mazegaki"))
                i += mz_len
                continue
            sub_sei = restore_mazegaki_subcompound(m, _convert_kanji_chars, kakikae_map)
            if sub_sei is not None:
                spans.append(LatticeSpan(m.surface(), (sub_sei,), "mazegaki"))
                i += 1
                continue
            if m.surface() not in kakikae_map and m.surface() not in COMPOUND_1TON_MAP:
                auto_sei = restore_mazegaki_auto(m, _convert_kanji_chars, kakikae_map)
                if auto_sei is not None:
                    spans.append(LatticeSpan(m.surface(), (auto_sei,), "mazegaki_auto"))
                    i += 1
                    continue

        # Deterministic その余 -> その餘 ("the rest of", NEVER first-person pronoun 余)
        if m.surface() == "その余":
            spans.append(LatticeSpan("その余", ("その餘",), "sono_yo"))
            i += 1
            continue

        # Idiomatic 〜線を画す / 境界を画す / 時代を画す / 紀元を画す -> always 劃す (demarcate)
        if (
            m.surface().startswith("画")
            and m.part_of_speech()[0] == "動詞"
            and m.dictionary_form() in ("画す", "画する")
            and i >= 2
            and morphemes[i - 1].surface() == "を"
            and morphemes[i - 2].surface().endswith(("線", "界", "境", "時代", "時期", "紀元"))
        ):
            spans.append(LatticeSpan(m.surface(), ("劃" + m.surface()[1:],), "idiom_kakusu"))
            i += 1
            continue

        # Repair Sudachi mis-tokenizing で + しょう(賞/章/省) before a case particle as aux でしょう
        if (
            m.surface() == "でしょう"
            and m.part_of_speech()[0] == "助動詞"
            and i + 1 < n
            and morphemes[i + 1].part_of_speech()[:2] == ("助詞", "格助詞")
        ):
            lex = _get_lexicon()
            sh_hits = lex.lookup_kana("しょう")
            sh_cands = tuple(dict.fromkeys(["しょう", *sh_hits])) if sh_hits else ("しょう",)
            spans.append(LatticeSpan("で", ("で",), "particle_de"))
            spans.append(
                _for_profile(LatticeSpan("しょう", sh_cands, "lexicon_kana_ambig"), "名詞", "", profile)
            )
            i += 1
            continue

        # Merge multi-token fixed compounds if Sudachi split them (e.g. 大阪 + 弁, 仮名 + 遣い, 思い + 違い, 問い + 正し)
        if i + 1 < n:
            s1_m = m.surface()
            s2_m = morphemes[i + 1].surface()
            if s1_m == "その" and s2_m == "余":
                spans.append(LatticeSpan("その余", ("その餘",), "sono_yo"))
                i += 2
                continue
            # Classical / literary Sudachi split repairs (kanji stem + split kana ending)
            if s1_m in ("尚", "猶") and s2_m == "お":
                spans.append(LatticeSpan(s1_m + "お", (s1_m + "ほ",), "nao_kanji"))
                i += 2
                continue
            if s1_m == "仮令" and s2_m == "い":
                spans.append(LatticeSpan("仮令い", ("假令ひ",), "tatohi_kanji"))
                i += 2
                continue
            if s1_m == "怯" and s2_m == "ず":
                spans.append(LatticeSpan("怯ず", ("怯づ",), "ozuo_kanji"))
                i += 2
                continue
            if s1_m in ("栽", "饑", "飢") and s2_m == "え":
                spans.append(LatticeSpan(s1_m + "え", (_convert_kanji_chars(s1_m) + "ゑ",), "shimo2_wa_split"))
                i += 2
                continue
            if s1_m == "打" and s2_m == "え" and i + 2 < n and morphemes[i + 2].surface().startswith("み"):
                spans.append(LatticeSpan("打え", ("打ゑ",), "shimo2_wa_split"))
                i += 2
                continue
            if s1_m in ("瞑", "捻", "捩") and s2_m in ("じ", "じる", "じれ", "じろ", "じよ"):
                spans.append(LatticeSpan(s1_m + s2_m, (s1_m + "ぢ" + s2_m[1:],), "meiji_yotsugana"))
                i += 2
                continue
            if s1_m == "魂" and s2_m == "ごい":
                spans.append(LatticeSpan("魂ごい", ("魂ごひ",), "tamagohi"))
                i += 2
                continue
            if s1_m in ("召", "宮", "お") and s2_m == "仕い":
                if (
                    i + 3 < n
                    and morphemes[i + 2].surface() == "と"
                    and morphemes[i + 3].surface() == "う"
                ):
                    spans.append(LatticeSpan(s1_m + "仕いとう", (s1_m + "仕ひたう",), "tsukahi_tau_split"))
                    i += 4
                    continue
                spans.append(LatticeSpan(s1_m + s2_m, (s1_m + "仕ひ",), "tsukahi_split"))
                i += 2
                continue
            if (
                s1_m in ("悼", "煩", "疑", "紛", "忌", "呪", "狂", "賑", "嘆", "慕", "願", "厭", "饒", "美")
                and s2_m.startswith("わし")
            ):
                spans.append(
                    LatticeSpan(s1_m + s2_m, (_convert_kanji_chars(s1_m) + "はし" + s2_m[2:],), "adj_washi_split")
                )
                i += 2
                continue
            if (
                s1_m in ("悼", "煩", "疑", "紛", "忌", "呪", "狂", "賑", "嘆", "慕", "願", "厭", "饒", "美")
                and s2_m == "わ"
                and i + 2 < n
                and morphemes[i + 2].surface().startswith("し")
            ):
                s3_m = morphemes[i + 2].surface()
                spans.append(
                    LatticeSpan(s1_m + "わ" + s3_m, (_convert_kanji_chars(s1_m) + "は" + s3_m,), "adj_washi_split")
                )
                i += 3
                continue
            if s1_m == "ちい" and s2_m in ("さき", "さく", "さし", "さけれ", "さな"):
                spans.append(LatticeSpan("ちい" + s2_m, ("ちひ" + s2_m,), "chihisa_split"))
                i += 2
                continue
            # Classical 給ふ (たまえり/たまいつ/たまいたる/たまいたれ/たまいぬ) mis-split by Sudachi
            if (
                s1_m == "た"
                and s2_m == "ま"
                and i + 2 < n
                and morphemes[i + 2].surface() in ("えり", "いつ", "いたる", "いたれ")
            ):
                s3_m = morphemes[i + 2].surface()
                tamafu_map = {"えり": "たまへり", "いつ": "たまひつ", "いたる": "たまひたる", "いたれ": "たまひたれ"}
                spans.append(LatticeSpan("たま" + s3_m, (tamafu_map[s3_m],), "tamafu_split"))
                i += 3
                continue
            if (
                s1_m == "た"
                and s2_m == "まい"
                and i + 2 < n
                and morphemes[i + 2].surface() in ("ぬ", "つ", "けり", "ける", "し", "たり", "たる")
            ):
                spans.append(LatticeSpan("たまい", ("たまひ",), "tamafu_split"))
                i += 2
                continue
            if s1_m == "玉" and s2_m == "え" and i > 0 and morphemes[i - 1].part_of_speech()[0] == "動詞":
                spans.append(LatticeSpan("玉え", ("玉へ",), "tamafu_ateji"))
                i += 2
                continue
            # Literary kanji + split kana endings (迷える子, 舞えり, 啣えた, 壊え, 擦合う, 寄合わす, 居わせ, 漾わ, 貰わっ, 聾い, 草生い, 結いたる, 潜めいたる, 教うべき, 堪うべからず, かぞうる)
            if s1_m == "迷" and s2_m.startswith("える"):
                spans.append(LatticeSpan(s1_m + s2_m, ("迷へる" + _convert_kanji_chars(s2_m[2:]),), "ha_yodan_split"))
                i += 2
                continue
            if s1_m == "舞" and s2_m == "えり":
                spans.append(LatticeSpan("舞えり", ("舞へり",), "ha_yodan_split"))
                i += 2
                continue
            if s1_m in ("啣", "壊", "堪") and s2_m in ("え", "えた", "えて"):
                spans.append(LatticeSpan(s1_m + s2_m, (_convert_kanji_chars(s1_m) + "へ" + s2_m[1:],), "ha_shimo2_split"))
                i += 2
                continue
            if s1_m in ("擦合", "寄合", "徜徉") and s2_m in ("う", "わ"):
                spans.append(LatticeSpan(s1_m + s2_m, (_convert_kanji_chars(s1_m) + ("ふ" if s2_m == "う" else "は"),), "ha_yodan_split"))
                i += 2
                continue
            if s1_m in ("居", "漾", "貰") and s2_m in ("わ", "わっ"):
                spans.append(LatticeSpan(s1_m + s2_m, (_convert_kanji_chars(s1_m) + "は" + s2_m[1:],), "ha_yodan_split"))
                i += 2
                continue
            if s1_m in ("聾", "草生") and s2_m.startswith("い"):
                spans.append(LatticeSpan(s1_m + s2_m, (_convert_kanji_chars(s1_m) + "ひ" + s2_m[1:],), "ha_yodan_split"))
                i += 2
                continue
            if s1_m == "結" and s2_m in ("いたる", "いて"):
                spans.append(LatticeSpan(s1_m + s2_m, ("結ひ" + s2_m[1:],), "ha_yodan_split"))
                i += 2
                continue
            if s1_m == "潜め" and s2_m in ("いたる", "いて"):
                spans.append(LatticeSpan(s1_m + s2_m, ("潛めゐ" + s2_m[1:],), "wiru_split"))
                i += 2
                continue
            if s1_m == "うし" and s2_m == "ない" and i + 2 < n and morphemes[i + 2].surface() in ("し", "ぬ", "つ", "けり", "て", "た", "、"):
                spans.append(LatticeSpan("うしない", ("うしなひ",), "ushinahi_split"))
                i += 2
                continue
            if s1_m == "位" and s2_m == "い" and i + 2 < n and morphemes[i + 2].surface() in ("の", "は", "が", "に", "で", "だ", "です", "も", "、", "。", "書ける", "できる"):
                spans.append(LatticeSpan("位い", ("位ゐ",), "kurawi_kanji"))
                i += 2
                continue
            # Pre-war 古 + 臭い -> keep 臭い (adjective クサイ), NEVER deverbal noun 臭ひ
            if s1_m in ("古", "青", "泥", "土", "田舎", "黴", "カビ", "焦げ", "酒", "汗", "生", "油", "魚", "血", "煙", "薬", "小", "甘", "酸", "辛", "塩") and s2_m == "臭い":
                spans.append(_convert_token_to_span(m, morphemes[i - 1] if i > 0 else None, morphemes[i + 1], profile, kakikae_map))
                spans.append(LatticeSpan("臭い", ("臭い",), "adj_kusai_guard"))
                i += 2
                continue
            # に/へ + は(助詞) + いる(動詞): allow neural disambiguation between はひる (入る) and はゐる (は居る)
            if (
                s1_m == "は"
                and m.part_of_speech()[0] == "助詞"
                and i > 0
                and morphemes[i - 1].surface() in ("に", "へ")
                and morphemes[i + 1].dictionary_form() == "いる"
                and s2_m.startswith("い")
            ):
                spans.append(
                    LatticeSpan("は" + s2_m, ("はゐ" + s2_m[1:], "はひ" + s2_m[1:]), "ha_hiru_or_wiru")
                )
                i += 2
                continue
            if s2_m == "づかい" and _HAS_KANJI_RE.search(s1_m):
                spans.append(_convert_token_to_span(m, morphemes[i - 1] if i > 0 else None, morphemes[i + 1], profile, kakikae_map))
                spans.append(LatticeSpan("づかい", ("づかひ",), "suffix_dukahi"))
                i += 2
                continue
            if s1_m == "隠" and s2_m == "も" and i + 2 < n and morphemes[i + 2].surface() in ("うて", "うた"):
                s3_m = morphemes[i + 2].surface()
                spans.append(LatticeSpan("隠も" + s3_m, ("隱ま" + s3_m,), "kakumaute_split"))
                i += 3
                continue
            if s1_m == "ふん" and s2_m == "づかまえ":
                spans.append(LatticeSpan("ふんづかまえ", ("ふんづかまへ",), "tsukamahe_split"))
                i += 2
                continue
            if s1_m == "羽" and s2_m == "づくろ" and i + 2 < n and morphemes[i + 2].surface() == "いす":
                spans.append(LatticeSpan("羽づくろいす", ("羽づくろひす",), "hadukurohi_split"))
                i += 3
                continue
            if s1_m == "が" and s2_m == "よう" and i + 2 < n and morphemes[i + 2].surface() == "に":
                spans.append(LatticeSpan("がよう", ("がやう",), "gayau_split"))
                i += 2
                continue
            if s1_m == "べき" and s2_m == "よう" and i + 2 < n and morphemes[i + 2].surface() in ("も", "が", "は", "の", "を", "に"):
                spans.append(LatticeSpan("べき", ("べき",), "aux_fixed"))
                spans.append(LatticeSpan("よう", ("やう",), "nominal_yau_beki"))
                i += 2
                continue
            if s1_m == "よう" and s2_m == "〳〵":
                spans.append(LatticeSpan("よう", ("やう",), "yauyau_kunoji"))
                spans.append(LatticeSpan("〳〵", ("〳〵",), "non_ja"))
                i += 2
                continue
            if s1_m == "おそれげ" and s2_m == "ものう":
                spans.append(LatticeSpan("おそれげ", ("おそれげ",), "identity"))
                spans.append(LatticeSpan("ものう", ("もなう",), "adj_uonbin_monau"))
                i += 2
                continue
            # 言い (言ひ) mis-tagged as 形容詞 いい: 〜といい / いいたり / いいたる / いいよう / いいさま / いい立て
            if (
                s1_m == "と"
                and s2_m == "いい"
                and morphemes[i + 1].part_of_speech()[0] == "形容詞"
                and i + 2 < n
                and morphemes[i + 2].part_of_speech()[0] in ("名詞", "代名詞", "補助記号")
            ):
                nxt2 = morphemes[i + 2].surface()
                if nxt2 not in ("こと", "事", "もの", "物", "人", "の", "ところ", "所", "方", "話", "気", "氣", "感じ", "加減", "具合", "工合", "塩梅", "あんばい", "日", "天気", "天氣", "風", "聲", "声", "音", "色", "味", "香り", "匂い", "顔", "目", "手", "頭", "心", "気持ち", "氣持ち", "思い", "思ひ", "わけ", "訳", "譯", "はず", "筈", "つもり", "積り", "よう", "やう", "ほど", "程", "くらい", "位", "ばかり", "だけ", "ね", "な", "よ", "わ", "さ", "か", "ぞ", "ぜ", "なあ", "ねえ"):
                    spans.append(LatticeSpan("と", ("と",), "particle"))
                    spans.append(LatticeSpan("いい", ("いひ", "いい"), "to_ihi"))
                    i += 2
                    continue
            if (
                s1_m == "いい"
                and m.part_of_speech()[0] == "形容詞"
                and (
                    s2_m in (
                        "たり", "たる", "さま", "立て", "出し", "掛け", "残し", "捨て", "放ち", "過ぎ", "付け", "つけ", "慣れ",
                        "ける", "けり", "けれ", "たまふ", "たまへ", "たまひ", "たまう", "たまえ", "たまい", "ぬ", "つ", "つつ", "て",
                    )
                    or (s2_m == "よう" and i + 2 < n and morphemes[i + 2].surface() in ("も", "が", "は", "の"))
                    or (s2_m == "し" and i + 2 < n and morphemes[i + 2].surface() in ("所", "ところ", "もの", "こと", "如く", "ごとく"))
                )
            ):
                spans.append(LatticeSpan("いい", ("いひ",), "ihi_verb_split"))
                i += 1
                continue
            # Classical ハ行上二段 用ふる split by Sudachi as 用(名詞) + うる(動詞)
            if s1_m == "用" and s2_m == "うる" and morphemes[i + 1].part_of_speech()[0] == "動詞":
                spans.append(LatticeSpan("用うる", ("用ふる",), "bungo_mochifuru"))
                i += 2
                continue
            # Unambiguous Daijirin4 compound たえ + がたい/がたく -> たへがたい/たへがたく (堪え難い)
            if s1_m == "たえ" and s2_m in ("がたい", "がたく", "がたき", "がたし", "がたくて"):
                spans.append(LatticeSpan("たえ" + s2_m, ("たへ" + s2_m,), "lexicon_unambig_tahegatai"))
                i += 2
                continue
            # 3-token Sudachi over-split of Daijirin4 かおばせ (か+おば+せ -> かほばせ)
            if s1_m == "か" and s2_m == "おば" and i + 2 < n and morphemes[i + 2].surface() == "せ":
                spans.append(LatticeSpan("かおばせ", ("かほばせ",), "kana_3tok_kahobase"))
                i += 3
                continue
            # 3-token Sudachi over-split of を + うしない + し/て/た (う+し+ない -> うしなひ)
            if (
                i > 0
                and morphemes[i - 1].surface() == "を"
                and s1_m == "う"
                and s2_m == "し"
                and i + 3 < n
                and morphemes[i + 2].surface() == "ない"
                and morphemes[i + 3].surface() in ("し", "て", "た", "たる", "たり")
            ):
                spans.append(LatticeSpan("うしない", ("うしなひ",), "kana_3tok_ushinahi"))
                i += 3
                continue
            # Pre-war large-ya じや (= ぢや, contracted では) split as じ(助動詞) + や(助詞)
            if (
                s1_m == "じ"
                and s2_m == "や"
                and m.part_of_speech()[0] == "助動詞"
                and i + 2 < n
                and morphemes[i + 2].surface() in ("ござい", "ござる", "ない", "なかっ", "なし", "なく", "あり", "ある", "ねえ", "ねぇ")
            ):
                spans.append(LatticeSpan("じや", ("ぢや",), "copula_jiya_to_diya"))
                i += 2
                continue
            if s1_m == "工合" and s2_m == "い":
                spans.append(LatticeSpan("工合い", ("工合ひ",), "fixed_mixed_noun"))
                i += 2
                continue
            if (
                s1_m == "唄う"
                and s2_m == "たい"
                and i + 2 < n
                and morphemes[i + 2].surface() in ("の", "が", "を", "に", "は", "だ", "です")
            ):
                spans.append(LatticeSpan("唄うたい", ("唄うたひ",), "utautahi_split"))
                i += 2
                continue
            if s1_m == "なん" and s2_m == "じら":
                spans.append(LatticeSpan("なんじら", ("なんぢら",), "nanji_bungo"))
                i += 2
                continue
            if s1_m == "なん" and s2_m == "じ" and m.part_of_speech()[0] in ("名詞", "代名詞"):
                spans.append(LatticeSpan("なんじ", ("なんぢ", "なんじ"), "nanji_homograph"))
                i += 2
                continue
            if (
                s2_m == "がわ"
                and s1_m in ("両", "右", "左", "片", "向う", "向こう", "反対", "外", "内", "表", "裏", "北", "南", "東", "西", "川", "海", "山", "道", "窓", "岸", "手前")
            ):
                spans.append(_convert_token_to_span(m, morphemes[i - 1] if i > 0 else None, morphemes[i + 1], profile, kakikae_map))
                spans.append(LatticeSpan("がわ", ("がは",), "noun_gaha"))
                i += 2
                continue
            # 〜ていやしない / 〜ていやしません (= 〜てゐやしない)
            if (
                s1_m in ("て", "で")
                and s2_m in ("いや", "いやし")
                and i + 2 < n
                and morphemes[i + 2].surface().startswith(("し", "せ", "ませ", "ない", "ぬ", "ん"))
            ):
                spans.append(LatticeSpan(s1_m, (s1_m,), "particle"))
                spans.append(LatticeSpan(s2_m, ("ゐ" + s2_m[1:],), "te_wiya"))
                i += 2
                continue
            # Bogus Sudachi loanword noun のいる (Noire/Neuer) when actually の + ゐる
            if s1_m == "のいる" and m.part_of_speech()[0] == "名詞":
                spans.append(LatticeSpan("のいる", ("のゐる", "のいる"), "no_wiru_split"))
                i += 1
                continue
            # 補助動詞 て + おる -> always をる (never modern おる)
            if (
                s1_m in ("て", "で")
                and morphemes[i + 1].dictionary_form() == "おる"
                and s2_m.startswith("お")
                and s2_m != "おり"
            ):
                spans.append(LatticeSpan(s1_m, (s1_m,), "particle"))
                spans.append(LatticeSpan(s2_m, ("を" + s2_m[1:],), "te_woru"))
                i += 2
                continue
            # Precision guards against Sudachi mis-tokenization:
            # 1) ば + まず (汗ばまず -> NOT 汗ばまづ)
            if s1_m == "ば" and s2_m == "まず":
                spans.append(LatticeSpan("ば", ("ば",), "particle"))
                spans.append(LatticeSpan("まず", ("まず",), "bamazu_guard"))
                i += 2
                continue
            # 2) におい + で (鎌倉においでなされたら -> NOT にほひで)
            if s1_m == "におい" and s2_m == "で" and i + 2 < n and morphemes[i + 2].surface().startswith(("なさ", "くだ", "下さ", "にな", "に成", "遊", "ませ", "まし", "、", "。")) or (
                s1_m == "におい" and s2_m == "で" and i > 0 and morphemes[i - 1].part_of_speech()[0] == "名詞"
            ):
                spans.append(LatticeSpan("においで", ("においで",), "ni_oide_guard"))
                i += 2
                continue
            # 3) <漢語/名詞> + ずる (相応ずる -> NOT 相應づる)
            if (
                s2_m == "ずる"
                and morphemes[i + 1].part_of_speech()[0] == "副詞"
                and m.part_of_speech()[0] in ("名詞", "形状詞")
                and _HAS_KANJI_RE.search(s1_m)
            ):
                spans.append(_convert_token_to_span(m, morphemes[i - 1] if i > 0 else None, morphemes[i + 1], profile, kakikae_map))
                spans.append(LatticeSpan("ずる", ("ずる",), "sahen_zuru_guard"))
                i += 2
                continue
            # 4) 戦い + で (動き戦いでいて = そよいで -> NOT 戰ひで)
            if s1_m == "戦い" and s2_m == "で" and i + 2 < n and morphemes[i + 2].surface().startswith(("い", "ゐ", "お", "を")):
                spans.append(LatticeSpan("戦い", ("戰い",), "soyoide_guard"))
                spans.append(LatticeSpan("で", ("で",), "particle"))
                i += 2
                continue
            # 5) ず + やとわ + れ (あらずやとわれと -> NOT やとはれ)
            if s1_m == "ず" and s2_m == "やとわ" and i + 2 < n and morphemes[i + 2].surface() == "れ":
                spans.append(LatticeSpan("ず", ("ず",), "aux_fixed"))
                spans.append(LatticeSpan("やとわれ", ("やとわれ",), "yatoware_guard"))
                i += 3
                continue
            # 6) かい + やり/やる/やっ (掻い遣る -> NOT 買ひ遣る)
            if s1_m == "かい" and s2_m.startswith(("やり", "やる", "やっ", "やら", "やれ")):
                spans.append(LatticeSpan("かい", ("かい",), "kaiyaru_guard"))
                i += 1
                continue
            # 7) 教うべき / 堪うべからず / 憂うる / かぞうる (文語下二段-ハ行 split)
            if (
                s2_m in ("うる", "うれ", "う")
                and (
                    s1_m[-1:] in "答与與伝傳加支耐堪教備具控迎整唱称稱捉捕譬携訴数數考抑押替換変變添構憂"
                    or s1_m == "かぞ"
                )
                and (s2_m != "う" or (i + 2 < n and morphemes[i + 2].surface().startswith("べ")))
            ):
                spans.append(
                    LatticeSpan(s1_m + s2_m, (_convert_kanji_chars(s1_m) + "ふ" + s2_m[1:],), "bungo_ha_shimo2")
                )
                i += 2
                continue
            # 8) お + お + 大-compound (おお声 -> おほ聲, おおきみ -> おほきみ, おお有り -> おほ有り)
            if (
                s1_m == "お"
                and s2_m == "お"
                and i + 2 < n
                and morphemes[i + 2].surface()
                in ("きみ", "声", "聲", "有り", "あり", "昔", "方", "風", "雨", "波", "勢", "通り", "急ぎ", "騒ぎ", "喜び", "笑い", "男", "女", "殿", "水", "雪", "火事", "仕事", "掃除")
            ):
                spans.append(LatticeSpan("おお", ("おほ",), "oho_prefix_split"))
                i += 2
                continue
            if (
                s1_m == "は"
                and s2_m == "かない"
                and i + 2 < n
                and morphemes[i + 2].part_of_speech()[0] in ("名詞", "接尾辞")
            ):
                # 儚い + 名詞 mis-split as particle は + かない (叶う)
                spans.append(LatticeSpan("はかない", ("はかない",), "adj_hakanai_guard"))
                i += 2
                continue
            if (
                s1_m == "身"
                and s2_m == "が"
                and i + 2 < n
                and morphemes[i + 2].surface().startswith("わり")
            ):
                s3_m = morphemes[i + 2].surface()
                spans.append(LatticeSpan("身が" + s3_m, ("身がは" + s3_m[1:],), "migahari_split"))
                i += 3
                continue
            if s1_m == "え" and s2_m == "とき" and m.part_of_speech()[0] in ("感動詞", "名詞"):
                spans.append(LatticeSpan("えとき", ("ゑとき",), "wetoki_split"))
                i += 2
                continue
            pair = s1_m + s2_m
            if pair in kakikae_map:
                spans.append(LatticeSpan(pair, (kakikae_map[pair],), "kakikae_merged"))
                i += 2
                continue
            if pair in COMPOUND_1TON_MAP:
                spans.append(LatticeSpan(pair, (COMPOUND_1TON_MAP[pair],), "compound_1toN_merged"))
                i += 2
                continue
            if pair in DIRECT_KANA_LEXICON and (sp := _pair_span(morphemes, i, profile, kakikae_map)):
                spans.append(sp)
                i += 2
                continue
            # Repair Sudachi hiragana kango mis-splits when JION:ON (e.g. りょうき+んで -> りょうきん+で,
            # じょう(接頭辞)+けん -> じょうけん, りょう(固有名詞)+よう(接尾辞) -> りょうよう)
            if profile.jion == JionMode.ON:
                s1 = m.surface()
                s2 = morphemes[i + 1].surface()
                p1_tuple = m.part_of_speech()
                p2_tuple = morphemes[i + 1].part_of_speech()
                if (
                    len(s1) >= 2
                    and _HIRAGANA_RE.match(s1)
                    and s2 == "んで"
                    and p2_tuple[0] in ("接続詞", "助詞")
                ):
                    cand_n = s1 + "ん"
                    if cand_n not in MODERN_IDENTITY_GUARD:
                        hits_n = _get_lexicon().lookup_kana(cand_n)
                        if hits_n:
                            spans.append(
                                _for_profile(
                                    LatticeSpan(
                                        cand_n,
                                        tuple(dict.fromkeys([cand_n, *hits_n])),
                                        "lexicon_kana_ambig",
                                    ),
                                    "名詞",
                                    "",
                                    profile,
                                )
                            )
                            spans.append(LatticeSpan("で", ("で",), "particle_de"))
                            i += 2
                            continue
                if (
                    len(s1) >= 2
                    and len(s2) >= 2
                    and 4 <= len(pair) <= 7
                    and _HIRAGANA_RE.match(s1)
                    and _HIRAGANA_RE.match(s2)
                    and p1_tuple[0] not in ("助詞", "助動詞")
                    and p2_tuple[0] not in ("助詞", "助動詞")
                    and (
                        p1_tuple[0] == "接頭辞"
                        or p1_tuple[1] == "固有名詞"
                        or (p2_tuple[0] == "接尾辞" and not (p1_tuple[0] == "動詞" and s2 == "よう"))
                    )
                    and pair not in MODERN_IDENTITY_GUARD
                    and pair not in KANA_HOMOGRAPH_CANDIDATES
                ):
                    hits_pair = _get_lexicon().lookup_kana(pair)
                    if hits_pair:
                        spans.append(
                            _for_profile(
                                LatticeSpan(
                                    pair,
                                    tuple(dict.fromkeys([pair, *hits_pair])),
                                    "lexicon_kana_ambig",
                                ),
                                "名詞",
                                "",
                                profile,
                            )
                        )
                        i += 2
                        continue
                if (
                    len(s1) == 2
                    and len(s2) == 2
                    and s2.endswith("ん")
                    and _HIRAGANA_RE.match(s1)
                    and _HIRAGANA_RE.match(s2)
                    and (
                        (p1_tuple[0] in ("名詞", "形状詞", "接頭辞") and p2_tuple[0] == "助動詞")
                        or (p1_tuple[:2] == ("形状詞", "助動詞語幹") and p2_tuple[0] in ("名詞", "接尾辞"))
                    )
                    and i + 2 < n
                    and morphemes[i + 2].part_of_speech()[0] in ("名詞", "助詞", "接尾辞")
                    and pair not in MODERN_IDENTITY_GUARD
                    and pair not in KANA_HOMOGRAPH_CANDIDATES
                ):
                    hits_pair = _get_lexicon().lookup_kana(pair)
                    if hits_pair:
                        spans.append(
                            _for_profile(
                                LatticeSpan(
                                    pair,
                                    tuple(dict.fromkeys([pair, *hits_pair])),
                                    "lexicon_kana_ambig",
                                ),
                                "名詞",
                                "",
                                profile,
                            )
                        )
                        i += 2
                        continue
            if pair in ("仮名遣い", "思い違い", "笑い声"):
                merged_map = {"仮名遣い": "假名遣ひ", "思い違い": "思ひ違ひ", "笑い声": "笑ひ聲"}
                spans.append(LatticeSpan(pair, (merged_map[pair],), "fixed_merged"))
                i += 2
                continue
            if pair == "おこう" and i > 0 and morphemes[i - 1].surface() in ("に", "て"):
                spans.append(LatticeSpan(pair, ("おかう",), "aux_okau_merged"))
                i += 2
                continue
            if pair in ("きゅうきゅう", "だいしょう", "たいしょう", "こしょう", "せいちょう", "がいちゅう", "かいてん", "かんせい"):
                sp_m = LatticeSpan(pair, KANA_HOMOGRAPH_CANDIDATES[pair], "kana_homograph_merged")
                spans.append(_for_profile(sp_m, "名詞", "", profile))
                i += 2
                continue
            if (
                pair == "いけん"
                and m.surface() == "いけ"
                and morphemes[i + 1].surface() == "ん"
                and i + 2 < n
                and morphemes[i + 2].surface() in ("だ", "です", "の", "が", "を", "に", "は", "も", "と", "か")
            ):
                sp_m = LatticeSpan("いけん", KANA_HOMOGRAPH_CANDIDATES["いけん"], "kana_homograph_merged")
                spans.append(_for_profile(sp_m, "名詞", "", profile))
                i += 2
                continue

        # Decompose compound verbs (e.g. 思い浮べよう -> 思い + 浮べよう, 据えつけ -> 据え + つけ, 附け加え -> 附け + 加え)
        # via Sudachi SplitMode.A so each constituent verb gets exact historical conjugation!
        if (
            m.part_of_speech()[0] == "動詞"
            and m.surface() not in kakikae_map
            and m.surface() not in COMPOUND_1TON_MAP
            and m.surface() not in DIRECT_KANA_LEXICON
            and m.surface() not in KANA_HOMOGRAPH_CANDIDATES
        ):
            subs = list(m.split(SplitMode.A))
            if len(subs) >= 2 and "".join(s.surface() for s in subs) == m.surface():
                for j, sub in enumerate(subs):
                    sp_prev = subs[j - 1] if j > 0 else (morphemes[i - 1] if i > 0 else None)
                    sp_next = subs[j + 1] if j + 1 < len(subs) else (morphemes[i + 1] if i + 1 < n else None)
                    spans.append(_convert_token_to_span(sub, sp_prev, sp_next, profile, kakikae_map))
                i += 1
                continue

        prev_m = morphemes[i - 1] if i > 0 else None
        next_m = morphemes[i + 1] if i + 1 < n else None
        spans.append(_convert_token_to_span(m, prev_m, next_m, profile, kakikae_map))
        i += 1
    return spans


def build_lattice(text: str, profile: OrthographyProfile = PROFILE_STANDARD) -> list[LatticeSpan]:
    """Segment `text` with SudachiPy and build the orthographic candidate lattice."""
    tok = _get_tokenizer()
    kakikae_map = _active_kakikae_map(profile)

    if profile.mazegaki == MazegakiMode.ON:
        chunks = split_mazegaki_pretoken(text)
        if len(chunks) > 1 or (len(chunks) == 1 and chunks[0][1] is not None):
            spans: list[LatticeSpan] = []
            for chunk, cands in chunks:
                if cands is not None:
                    reason = (
                        "meta_mazegaki_mention"
                        if len(cands) == 1 and cands[0] == chunk
                        else ("mazegaki_ambig" if len(cands) > 1 else "mazegaki")
                    )
                    spans.append(LatticeSpan(chunk, cands, reason))
                elif chunk:
                    spans.extend(_build_lattice_chunk(chunk, profile, tok, kakikae_map))
            return spans

    return _build_lattice_chunk(text, profile, tok, kakikae_map)


def convert_symbolic(text: str, profile: OrthographyProfile = PROFILE_STANDARD) -> str:
    """Convert modern Japanese to 正字・正仮名 using the symbolic baseline (top lattice path)."""
    spans = build_lattice(text, profile)
    canonical = "".join(s.best for s in spans)
    return apply_projections(canonical, profile)
