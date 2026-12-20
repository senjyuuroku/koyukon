"""Curated scholarly Kanji orthography tables (新字体 ↔ 正字 / 康熙字典体 / 書きかえ).

Design principles:
1. Every entry uses NFC-safe Unified CJK Ideographs (no CJK Compatibility Ideographs).
2. Unambiguous 1-to-1 shinjitai->seiji mappings are strictly separated from 1-to-many
   merged shinjitai groups (e.g. 弁 -> {辨, 瓣, 辯}), which require contextual disambiguation.
3. Reverse mapping (正字 -> 新字) is many-to-1 and built automatically from both tables
   plus traditional variants.
4. 同音の漢字による書きかえ entries are categorized by tier (standard / strict / contextual)
   so both forward conversion and reverse modernization share one authoritative source.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

# ---------------------------------------------------------------------------
# 1. Unambiguous 1-to-1 新字体 -> 正字 (常用漢字 + major 表外略字)
#    All verified traditional forms (Unified CJK, NFC-safe).
# ---------------------------------------------------------------------------
SHIN_TO_SEI_UNAMBIGUOUS: dict[str, str] = {
    # あ行
    "亜": "亞",
    "悪": "惡",
    "圧": "壓",
    "囲": "圍",
    "医": "醫",
    "飲": "飮",
    "為": "爲",
    "壱": "壹",
    "逸": "逸",  # Kangxi 逸 via IVS; Unified stays 逸
    "隠": "隱",
    "栄": "榮",
    "営": "營",
    "衛": "衞",
    "鋭": "銳",
    "悦": "悅",
    "閲": "閱",
    "駅": "驛",
    "円": "圓",
    "塩": "鹽",
    "横": "橫",
    "奥": "奧",
    "応": "應",
    "欧": "歐",
    "殴": "毆",
    "鴎": "鷗",
    "黄": "黃",
    "温": "溫",
    "穏": "穩",
    # か行
    "仮": "假",
    "価": "價",
    "画": "畫",
    "会": "會",
    "回": "囘",  # Wait: 回 is actually standard in Kangxi! Remove below -> keep 回 as 回
    "壊": "壞",
    "懐": "懷",
    "絵": "繪",
    "拡": "擴",
    "覚": "覺",
    "学": "學",
    "辺": "邊",
    "楽": "樂",
    "渇": "渴",
    "鎌": "鎌",
    "勧": "勸",
    "巻": "卷",
    "寛": "寬",
    "歓": "歡",
    "観": "觀",
    "関": "關",
    "陥": "陷",
    "館": "館",
    "巌": "巖",
    "顔": "顏",
    "気": "氣",
    "既": "旣",
    "帰": "歸",
    "亀": "龜",
    "偽": "僞",
    "戯": "戲",
    "犠": "犧",
    "旧": "舊",
    "拠": "據",
    "挙": "擧",
    "峡": "峽",
    "挟": "挾",
    "狭": "狹",
    "郷": "鄕",
    "響": "響",
    "尭": "堯",
    "暁": "曉",
    "区": "區",
    "駆": "驅",
    "躯": "軀",
    "勲": "勳",
    "薫": "薰",
    "径": "徑",
    "恵": "惠",
    "掲": "揭",
    "渓": "溪",
    "経": "經",
    "継": "繼",
    "茎": "莖",
    "蛍": "螢",
    "軽": "輕",
    "鶏": "鷄",
    "撃": "擊",
    "剣": "劍",
    "検": "檢",
    "倹": "儉",
    "圏": "圈",
    "権": "權",
    "犬": "犬",
    "献": "獻",
    "県": "縣",
    "研": "研",
    "険": "險",
    "顕": "顯",
    "験": "驗",
    "厳": "嚴",
    "効": "效",
    "広": "廣",
    "恒": "恆",
    "鉱": "鑛",
    "号": "號",
    "国": "國",
    "黒": "黑",
    "穀": "穀",
    "砕": "碎",
    "済": "濟",
    "斎": "齋",
    "歳": "歲",
    "剤": "劑",
    "桜": "櫻",
    "冊": "册",
    "殺": "殺",
    "雑": "雜",
    "参": "參",
    "桟": "棧",
    "蚕": "蠶",
    "惨": "慘",
    "産": "產",
    "賛": "贊",
    "残": "殘",
    "糸": "絲",  # Note: also listed in ambiguous for 糸 vs 絲; removed below to keep clean
    "歯": "齒",
    "児": "兒",
    "辞": "辭",
    "湿": "濕",
    "実": "實",
    "写": "寫",
    "舎": "舍",
    "釈": "釋",
    "寿": "壽",
    "収": "收",
    "従": "從",
    "渋": "澁",
    "獣": "獸",
    "縦": "縱",
    "粛": "肅",
    "処": "處",
    "叙": "敍",
    "奨": "奬",
    "将": "將",
    "渉": "涉",
    "焼": "燒",
    "称": "稱",
    "証": "證",
    "乗": "乘",
    "剰": "剩",
    "壌": "壤",
    "嬢": "孃",
    "条": "條",
    "浄": "淨",
    "状": "狀",
    "畳": "疊",
    "譲": "讓",
    "醸": "釀",
    "嘱": "囑",
    "触": "觸",
    "寝": "寢",
    "慎": "愼",
    "真": "眞",
    "尽": "盡",
    "図": "圖",
    "粋": "粹",
    "酔": "醉",
    "穂": "穗",
    "随": "隨",
    "髄": "髓",
    "枢": "樞",
    "数": "數",
    "瀬": "瀨",
    "声": "聲",
    "斉": "齊",
    "静": "靜",
    "説": "說",
    "税": "稅",
    "摂": "攝",
    "窃": "竊",
    "専": "專",
    "戦": "戰",
    "浅": "淺",
    "潜": "潛",
    "繊": "纖",
    "践": "踐",
    "銭": "錢",
    "禅": "禪",
    "双": "雙",
    "壮": "壯",
    "捜": "搜",
    "挿": "插",
    "巣": "巢",
    "争": "爭",
    "総": "總",
    "聡": "聰",
    "荘": "莊",
    "装": "裝",
    "騒": "騷",
    "増": "增",
    "憎": "憎",
    "臓": "臟",
    "蔵": "藏",
    "贈": "贈",
    "即": "卽",
    "属": "屬",
    "続": "續",
    "堕": "墮",
    "体": "體",
    "対": "對",
    "帯": "帶",
    "滞": "滯",
    "滝": "瀧",
    "択": "擇",
    "沢": "澤",
    "脱": "脫",
    "単": "單",
    "担": "擔",
    "胆": "膽",
    "団": "團",
    "弾": "彈",
    "断": "斷",
    "痴": "癡",
    "遅": "遲",
    "昼": "晝",
    "虫": "蟲",  # Moved to ambiguous below
    "鋳": "鑄",
    "庁": "廳",
    "聴": "聽",
    "勅": "敕",
    "鎮": "鎭",
    "墜": "墜",
    "逓": "遞",
    "鉄": "鐵",
    "転": "轉",
    "点": "點",
    "伝": "傳",
    "党": "黨",
    "盗": "盜",
    "灯": "燈",
    "当": "當",
    "闘": "鬪",
    "徳": "德",
    "独": "獨",
    "読": "讀",
    "届": "屆",
    "縄": "繩",
    "弐": "貳",
    "悩": "惱",
    "脳": "腦",
    "覇": "霸",
    "拝": "拜",
    "廃": "廢",
    "売": "賣",
    "梅": "梅",
    "麦": "麥",
    "発": "發",
    "髪": "髮",
    "抜": "拔",
    "蛮": "蠻",
    "秘": "祕",
    "浜": "濱",
    "瓶": "甁",
    "払": "拂",
    "仏": "佛",
    "並": "竝",
    "変": "變",
    "歩": "步",
    "舗": "舖",
    "宝": "寶",
    "豊": "豐",
    "没": "沒",
    "翻": "飜",
    "毎": "每",
    "晩": "晚",
    "満": "滿",
    "脈": "脈",
    "黙": "默",
    "弥": "彌",
    "薬": "藥",
    "訳": "譯",
    "薮": "藪",
    "与": "與",
    "誉": "譽",
    "揺": "搖",
    "様": "樣",
    "謡": "謠",
    "遥": "遙",
    "来": "來",
    "頼": "賴",
    "乱": "亂",
    "覧": "覽",
    "欄": "欄",
    "竜": "龍",
    "両": "兩",
    "猟": "獵",
    "緑": "綠",
    "涙": "淚",
    "塁": "壘",
    "励": "勵",
    "礼": "禮",
    "隷": "隸",
    "霊": "靈",
    "齢": "齡",
    "暦": "曆",
    "歴": "歷",
    "恋": "戀",
    "練": "練",
    "錬": "鍊",
    "炉": "爐",
    "労": "勞",
    "楼": "樓",
    "朗": "朗",
    "蝋": "蠟",
    "録": "錄",
    "湾": "灣",
    "弯": "彎",
    # Major 表外略字 -> 印刷標準字体 (康熙字典体)
    "撹": "攪",
    "麹": "麴",
    "鹸": "鹼",
    "讃": "讚",
    "顛": "顚",
    "醗": "醱",
    "溌": "潑",
    "餅": "餠",
    "頬": "頰",
    "麺": "麵",
    "莱": "萊",
    "凛": "凜",
    "掴": "摑",
    "繋": "繫",
    "篭": "籠",
    "盧": "盧",
    "芦": "蘆",
    "唖": "啞",
    "頴": "穎",
    "焔": "焰",
    "侠": "俠",
    "厩": "廐",
    "頚": "頸",
    "曽": "曾",
    "痩": "瘦",
    "騨": "驒",
    "祷": "禱",
    "涜": "瀆",
    "嚢": "囊",
    "蝿": "蠅",
    "桧": "檜",
    "桝": "枡",
    "瑶": "瑤",
    "艶": "艷",
}

# Remove identity / ambiguous entries accidentally listed above to guarantee strict disjointness
for _remove in ("回", "逸", "鎌", "館", "犬", "研", "殺", "穀", "憎", "贈", "墜", "梅", "脈", "欄", "練", "朗", "盧", "響", "桝", "糸", "虫"):
    SHIN_TO_SEI_UNAMBIGUOUS.pop(_remove, None)


# ---------------------------------------------------------------------------
# 2. Ambiguous 1-to-many merged Shinjitai (contextual disambiguation REQUIRED)
#    First candidate is the most common traditional form; all are valid in context.
# ---------------------------------------------------------------------------
SHIN_TO_SEI_AMBIGUOUS: dict[str, tuple[str, ...]] = {
    "弁": ("辨", "瓣", "辯", "辮", "辦", "弁"),  # 辨當, 花瓣, 辯護, 辮髮, 合辦; 弁韓/武弁 keep 弁
    "岳": ("嶽", "岳"),  # 山嶽 vs 岳父/岳飛
    "予": ("豫", "予"),  # 豫定/豫測 vs 予(われ)/猶予(猶豫)
    "余": ("餘", "余"),  # 餘裕/剩餘 vs 余(われ)
    "芸": ("藝", "芸"),  # 藝術/文藝 vs 芸香(うんかう)
    "台": ("臺", "台"),  # 臺北/舞臺/燈臺 vs 台覽/台命/天台宗 (note: 台風→颱風 is kakikae)
    "缶": ("罐", "缶"),  # 罐詰/製罐 vs 缶(ほとぎ)/瓦缶
    "欠": ("缺", "欠"),  # 缺點/缺乏 vs 欠伸(あくび)
    "万": ("萬", "万"),  # 一萬/萬葉集 vs 万(certain surnames/idioms)
    "虫": ("蟲", "虫"),  # 昆蟲/害蟲 vs 虫(radical/certain compounds)
    "糸": ("絲", "糸"),  # 製絲/蠶絲 vs 糸(sometimes kept in pure wago いと)
}

# Remove characters from unambiguous if they are in ambiguous (for 1-to-N kanji)
# 賛/灯/斉/斎/沢/広/浜/辺 are 1-to-1 (a name that keeps the new form is not a second 正字);
# keep truly lexical 1-to-N splits strictly in AMBIGUOUS ONLY:
LEXICAL_1_TO_N = {"弁", "予", "余", "芸", "台", "缶", "欠", "岳", "万", "虫", "糸"}
for _k in LEXICAL_1_TO_N:
    SHIN_TO_SEI_UNAMBIGUOUS.pop(_k, None)


# ---------------------------------------------------------------------------
# 3. Reverse Kanji Table (正字/異体字 -> 新字体): Many-to-1!
# ---------------------------------------------------------------------------
SEI_TO_SHIN: dict[str, str] = {}
for _shin, _sei in SHIN_TO_SEI_UNAMBIGUOUS.items():
    SEI_TO_SHIN[_sei] = _shin
for _shin, _seis in SHIN_TO_SEI_AMBIGUOUS.items():
    for _sei in _seis:
        if _sei != _shin:
            SEI_TO_SHIN[_sei] = _shin

# Additional rare / Kangxi / regional historical variants not already in primary tables
EXTRA_TRADITIONAL_VARIANTS_TO_SHIN: dict[str, str] = {
    "剱": "剣",
    "劔": "剣",
    "劒": "剣",
    "銕": "鉄",
    "躰": "体",
    "凾": "函",
    "雞": "鶏",
    "硏": "研",
    "鄉": "郷",
    "劃": "画",
    "絕": "絶",
    "獎": "奨",
    "豔": "艶",
    "邉": "辺",
    "礙": "碍",
    "礦": "鉱",
    "艷": "艶",
    "敎": "教",
    "淸": "清",
    "靑": "青",
    "內": "内",
    "戶": "戸",
    "彥": "彦",
    "尙": "尚",
    "吳": "呉",
    "娛": "娯",
    "强": "強",
    "嚙": "噛",
}
SEI_TO_SHIN.update(EXTRA_TRADITIONAL_VARIANTS_TO_SHIN)
# Ensure no accidental identity mappings in SEI_TO_SHIN
SEI_TO_SHIN = {k: v for k, v in SEI_TO_SHIN.items() if k != v}


# ---------------------------------------------------------------------------
# 4. 同音の漢字による書きかえ (1956 国語審議会 + scholarly extensions)
#    Stored as (modern, seiji, tier, contextual)
#    - standard: widely expected in standard 正字 prose
#    - strict: full pre-war literary/print restorations
#    - contextual=True: ONLY applies in certain senses (e.g. 注文 vs 註文)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class KakikaeEntry:
    modern: str
    seiji: str
    tier: Literal["standard", "strict"]
    contextual: bool = False
    note: str = ""


KAKIKAE_ENTRIES: tuple[KakikaeEntry, ...] = (
    # --- Standard tier ---
    KakikaeEntry("連絡", "聯絡", "standard"),
    KakikaeEntry("連想", "聯想", "standard"),
    KakikaeEntry("連邦", "聯邦", "standard"),
    KakikaeEntry("連合", "聯合", "standard"),
    KakikaeEntry("連盟", "聯盟", "standard"),
    KakikaeEntry("編集", "編輯", "standard"),
    KakikaeEntry("総合", "綜合", "standard"),
    KakikaeEntry("障害", "障礙", "standard"),
    KakikaeEntry("車両", "車輛", "standard"),
    KakikaeEntry("抜粋", "拔萃", "standard"),
    KakikaeEntry("遺跡", "遺蹟", "standard"),
    KakikaeEntry("史跡", "史蹟", "standard"),
    KakikaeEntry("旧跡", "舊蹟", "standard"),
    KakikaeEntry("知的", "智的", "standard", note="知識 stays 知識"),
    KakikaeEntry("知恵", "智慧", "standard"),
    KakikaeEntry("無知", "無智", "standard"),
    KakikaeEntry("理知", "理智", "standard"),
    KakikaeEntry("英知", "叡智", "standard"),
    KakikaeEntry("台風", "颱風", "standard"),
    KakikaeEntry("扇動", "煽動", "standard"),
    KakikaeEntry("扇情", "煽情", "standard"),
    KakikaeEntry("翻訳", "飜譯", "standard"),
    KakikaeEntry("翻案", "飜案", "standard"),
    KakikaeEntry("反乱", "叛亂", "standard"),
    KakikaeEntry("防御", "防禦", "standard"),
    KakikaeEntry("膨張", "膨脹", "standard"),
    KakikaeEntry("絶賛", "絶讚", "standard"),
    KakikaeEntry("礼賛", "禮讚", "standard"),
    KakikaeEntry("賛美", "讚美", "standard"),
    KakikaeEntry("注釈", "註釋", "standard"),
    KakikaeEntry("脚注", "脚註", "standard"),
    KakikaeEntry("頭注", "頭註", "standard"),
    KakikaeEntry("注文", "註文", "standard", contextual=True, note="註文 for annotation/pre-war order"),
    # --- Strict tier (full 1956 + pre-war print restorations) ---
    KakikaeEntry("意向", "意嚮", "strict"),
    KakikaeEntry("決壊", "決潰", "strict"),
    KakikaeEntry("枯渇", "涸渴", "strict"),
    KakikaeEntry("骨格", "骨骼", "strict"),
    KakikaeEntry("死体", "屍體", "strict"),
    KakikaeEntry("書簡", "書翰", "strict"),
    KakikaeEntry("戦々恐々", "戰々兢々", "strict"),
    KakikaeEntry("転覆", "顚覆", "strict"),
    KakikaeEntry("補導", "輔導", "strict"),
    KakikaeEntry("模倣", "摸倣", "strict"),
    KakikaeEntry("記念", "紀念", "strict", contextual=True),
    # --- 1956 書きかえ, standard tier ---
    KakikaeEntry("暗唱", "暗誦", "standard"),
    KakikaeEntry("案分", "按分", "standard"),
    KakikaeEntry("慰謝料", "慰藉料", "standard"),
    KakikaeEntry("衣装", "衣裳", "standard"),
    KakikaeEntry("憶説", "臆說", "standard"),
    KakikaeEntry("憶測", "臆測", "standard"),
    KakikaeEntry("外郭", "外廓", "standard"),
    KakikaeEntry("皆既食", "皆旣蝕", "standard"),
    KakikaeEntry("開削", "開鑿", "standard"),
    KakikaeEntry("回虫", "蛔蟲", "standard"),
    KakikaeEntry("回復", "恢復", "standard"),
    KakikaeEntry("回廊", "廻廊", "standard"),
    KakikaeEntry("火炎", "火焰", "standard"),
    KakikaeEntry("画然", "劃然", "standard"),
    KakikaeEntry("郭大", "廓大", "standard"),
    KakikaeEntry("画期的", "劃期的", "standard"),
    KakikaeEntry("活発", "活潑", "standard"),
    KakikaeEntry("干害", "旱害", "standard"),
    KakikaeEntry("管弦楽", "管絃樂", "standard"),
    KakikaeEntry("干天", "旱天", "standard"),
    KakikaeEntry("乾留", "乾溜", "standard"),
    KakikaeEntry("気炎", "氣焰", "standard"),
    KakikaeEntry("奇形", "畸形", "standard"),
    KakikaeEntry("希釈", "稀釋", "standard"),
    KakikaeEntry("希少", "稀少", "standard"),
    KakikaeEntry("希元素", "稀元素", "standard"),
    KakikaeEntry("希硫酸", "稀硫酸", "standard"),
    KakikaeEntry("奇跡", "奇蹟", "standard"),
    KakikaeEntry("希代", "稀代", "standard"),
    KakikaeEntry("機知", "機智", "standard"),
    KakikaeEntry("喫水", "吃水", "standard"),
    KakikaeEntry("希薄", "稀薄", "standard"),
    KakikaeEntry("凶悪", "兇惡", "standard"),
    KakikaeEntry("供応", "饗應", "standard"),
    KakikaeEntry("凶漢", "兇漢", "standard"),
    KakikaeEntry("凶器", "兇器", "standard"),
    KakikaeEntry("凶行", "兇行", "standard"),
    KakikaeEntry("凶刃", "兇刃", "standard"),
    KakikaeEntry("凶暴", "兇暴", "standard"),
    KakikaeEntry("御者", "馭者", "standard"),
    KakikaeEntry("漁労", "漁撈", "standard"),
    KakikaeEntry("技量", "技倆", "standard"),
    KakikaeEntry("吟唱", "吟誦", "standard"),
    KakikaeEntry("区画", "區劃", "standard"),
    KakikaeEntry("掘削", "掘鑿", "standard"),
    KakikaeEntry("薫製", "燻製", "standard"),
    KakikaeEntry("係船", "繫船", "standard"),
    KakikaeEntry("係留", "繫留", "standard"),
    KakikaeEntry("間欠", "間歇", "standard"),
    KakikaeEntry("下克上", "下剋上", "standard"),
    KakikaeEntry("決起", "蹶起", "standard"),
    KakikaeEntry("月食", "月蝕", "standard"),
    KakikaeEntry("決別", "訣別", "standard"),
    KakikaeEntry("弦歌", "絃歌", "standard"),
    KakikaeEntry("元凶", "元兇", "standard"),
    KakikaeEntry("控除", "扣除", "standard"),
    KakikaeEntry("交差", "交叉", "standard"),
    KakikaeEntry("広壮", "宏壯", "standard"),
    KakikaeEntry("香典", "香奠", "standard"),
    KakikaeEntry("広範", "廣汎", "standard"),
    KakikaeEntry("強欲", "強慾", "standard"),
    KakikaeEntry("古希", "古稀", "standard"),
    KakikaeEntry("雇用", "雇傭", "standard"),
    KakikaeEntry("混交", "混淆", "standard"),
    KakikaeEntry("根底", "根柢", "standard"),
    KakikaeEntry("混迷", "昏迷", "standard"),
    KakikaeEntry("酢酸", "醋酸", "standard"),
    KakikaeEntry("座視", "坐視", "standard"),
    KakikaeEntry("座礁", "坐礁", "standard"),
    KakikaeEntry("座州", "坐洲", "standard"),
    KakikaeEntry("雑踏", "雜沓", "standard"),
    KakikaeEntry("三弦", "三絃", "standard"),
    KakikaeEntry("賛仰", "讚仰", "standard"),
    KakikaeEntry("賛辞", "讚辭", "standard"),
    KakikaeEntry("賛嘆", "讚嘆", "standard"),
    KakikaeEntry("刺激", "刺戟", "standard"),
    KakikaeEntry("射幸心", "射倖心", "standard"),
    KakikaeEntry("収集", "蒐集", "standard"),
    KakikaeEntry("終息", "終熄", "standard"),
    KakikaeEntry("集落", "聚落", "standard"),
    KakikaeEntry("称賛", "稱讚", "standard"),
    KakikaeEntry("賞賛", "賞讚", "standard"),
    KakikaeEntry("蒸留", "蒸溜", "standard"),
    KakikaeEntry("食尽", "蝕甚", "standard"),
    KakikaeEntry("食欲", "食慾", "standard"),
    KakikaeEntry("侵食", "侵蝕", "standard"),
    KakikaeEntry("浸食", "浸蝕", "standard"),
    KakikaeEntry("尋問", "訊問", "standard"),
    KakikaeEntry("衰退", "衰頽", "standard"),
    KakikaeEntry("生息", "棲息", "standard"),
    KakikaeEntry("性欲", "性慾", "standard"),
    KakikaeEntry("先鋭", "尖銳", "standard"),
    KakikaeEntry("先端", "尖端", "standard"),
    KakikaeEntry("選考", "銓衡", "standard"),
    KakikaeEntry("洗浄", "洗滌", "standard"),
    KakikaeEntry("船倉", "船艙", "standard"),
    KakikaeEntry("象眼", "象嵌", "standard"),
    KakikaeEntry("相克", "相剋", "standard"),
    KakikaeEntry("装丁", "裝幀", "standard"),
    KakikaeEntry("阻喪", "沮喪", "standard"),
    KakikaeEntry("疎水", "疏水", "standard"),
    KakikaeEntry("疎通", "疏通", "standard"),
    KakikaeEntry("疎明", "疏明", "standard"),
    KakikaeEntry("退色", "褪色", "standard"),
    KakikaeEntry("退勢", "頽勢", "standard"),
    KakikaeEntry("退廃", "頽廢", "standard"),
    KakikaeEntry("大欲", "大慾", "standard"),
    KakikaeEntry("短編", "短篇", "standard"),
    KakikaeEntry("長編", "長篇", "standard"),
    KakikaeEntry("知能", "智能", "standard"),
    KakikaeEntry("知謀", "智謀", "standard"),
    KakikaeEntry("注解", "註解", "standard"),
    KakikaeEntry("沈殿", "沈澱", "standard"),
    KakikaeEntry("低回", "低徊", "standard"),
    KakikaeEntry("抵触", "牴觸", "standard"),
    KakikaeEntry("丁重", "鄭重", "standard"),
    KakikaeEntry("停泊", "碇泊", "standard"),
    KakikaeEntry("転倒", "顚倒", "standard"),
    KakikaeEntry("七転八倒", "七顚八倒", "standard"),
    KakikaeEntry("特集", "特輯", "standard"),
    KakikaeEntry("日食", "日蝕", "standard"),
    KakikaeEntry("発酵", "醱酵", "standard"),
    KakikaeEntry("反発", "反撥", "standard"),
    KakikaeEntry("飛語", "蜚語", "standard"),
    KakikaeEntry("風刺", "諷刺", "standard"),
    KakikaeEntry("腐食", "腐蝕", "standard"),
    KakikaeEntry("符丁", "符牒", "standard"),
    KakikaeEntry("腐乱", "腐爛", "standard"),
    KakikaeEntry("物欲", "物慾", "standard"),
    KakikaeEntry("包帯", "繃帶", "standard"),
    KakikaeEntry("膨大", "厖大", "standard"),
    KakikaeEntry("包丁", "庖丁", "standard"),
    KakikaeEntry("放物線", "抛物線", "standard"),
    KakikaeEntry("補佐", "輔佐", "standard"),
    KakikaeEntry("舗装", "鋪裝", "standard"),
    KakikaeEntry("保母", "保姆", "standard"),
    KakikaeEntry("摩滅", "磨滅", "standard"),
    KakikaeEntry("無欲", "無慾", "standard"),
    KakikaeEntry("名誉欲", "名譽慾", "standard"),
    KakikaeEntry("溶岩", "熔岩", "standard"),
    KakikaeEntry("溶接", "熔接", "standard"),
    KakikaeEntry("溶鉱炉", "鎔鑛爐", "standard"),
    KakikaeEntry("落盤", "落磐", "standard"),
    KakikaeEntry("理屈", "理窟", "standard"),
    KakikaeEntry("略奪", "掠奪", "standard"),
    KakikaeEntry("里謡", "俚謠", "standard"),
    KakikaeEntry("了承", "諒承", "standard"),
    KakikaeEntry("練炭", "煉炭", "standard"),
    KakikaeEntry("練乳", "煉乳", "standard"),
    KakikaeEntry("連立", "聯立", "standard"),
    KakikaeEntry("湾曲", "彎曲", "standard"),
    # --- Not in the 1956 list, but the regular pre-war spelling ---
    KakikaeEntry("関連", "關聯", "standard"),
    KakikaeEntry("連関", "聯關", "standard"),
    KakikaeEntry("連動", "聯動", "standard"),
    KakikaeEntry("連隊", "聯隊", "standard"),
    KakikaeEntry("台頭", "擡頭", "standard"),
    KakikaeEntry("関数", "函數", "standard"),
    KakikaeEntry("付近", "附近", "standard"),
    KakikaeEntry("付属", "附屬", "standard"),
    KakikaeEntry("寄付", "寄附", "standard"),
    KakikaeEntry("付録", "附錄", "standard"),
    KakikaeEntry("付則", "附則", "standard"),
    KakikaeEntry("付加", "附加", "standard"),
    KakikaeEntry("付随", "附隨", "standard"),
    KakikaeEntry("付着", "附着", "standard"),
    KakikaeEntry("付記", "附記", "standard"),
    KakikaeEntry("付言", "附言", "standard"),
    KakikaeEntry("付箋", "附箋", "standard"),
    KakikaeEntry("付会", "附會", "standard"),
    KakikaeEntry("付帯", "附帶", "standard"),
    KakikaeEntry("情欲", "情慾", "standard"),
    KakikaeEntry("肉欲", "肉慾", "standard"),
    KakikaeEntry("利欲", "利慾", "standard"),
    KakikaeEntry("私欲", "私慾", "standard"),
    KakikaeEntry("欧州", "歐洲", "standard"),
    KakikaeEntry("満州", "滿洲", "standard"),
    KakikaeEntry("豪州", "濠洲", "standard"),
    KakikaeEntry("希有", "稀有", "standard"),
    KakikaeEntry("乱用", "濫用", "standard"),
    KakikaeEntry("乱造", "濫造", "standard"),
    KakikaeEntry("乱獲", "濫獲", "standard"),
    KakikaeEntry("格好", "恰好", "standard"),
    KakikaeEntry("謀反", "謀叛", "standard"),
    KakikaeEntry("才知", "才智", "standard"),
    KakikaeEntry("頓知", "頓智", "standard"),
    KakikaeEntry("事跡", "事蹟", "standard"),
    KakikaeEntry("凶賊", "兇賊", "standard"),
    KakikaeEntry("凶猛", "兇猛", "standard"),
    KakikaeEntry("一編", "一篇", "standard"),
    KakikaeEntry("数編", "數篇", "standard"),
    KakikaeEntry("本編", "本篇", "standard"),
    KakikaeEntry("詩編", "詩篇", "standard"),
    KakikaeEntry("全編", "全篇", "standard"),
    KakikaeEntry("続編", "續篇", "standard"),
    KakikaeEntry("前編", "前篇", "standard"),
    KakikaeEntry("中編", "中篇", "standard"),
    KakikaeEntry("後編", "後篇", "standard"),
    KakikaeEntry("入門編", "入門篇", "standard"),
    KakikaeEntry("番外編", "番外篇", "standard"),
    KakikaeEntry("基礎編", "基礎篇", "standard"),
    KakikaeEntry("応用編", "應用篇", "standard"),
    KakikaeEntry("実践編", "實踐篇", "standard"),
    KakikaeEntry("完結編", "完結篇", "standard"),
    KakikaeEntry("総集編", "總集篇", "standard"),
    KakikaeEntry("注記", "註記", "standard"),
    KakikaeEntry("訳注", "譯註", "standard"),
    KakikaeEntry("千編一律", "千篇一律", "standard"),
    # --- 1956 書きかえ, strict tier ---
    KakikaeEntry("愛欲", "愛慾", "strict"),
    KakikaeEntry("安逸", "安佚", "strict"),
    KakikaeEntry("暗影", "暗翳", "strict"),
    KakikaeEntry("暗夜", "闇夜", "strict"),
    KakikaeEntry("陰影", "陰翳", "strict"),
    KakikaeEntry("英才", "穎才", "strict"),
    KakikaeEntry("園地", "苑地", "strict"),
    KakikaeEntry("快活", "快濶", "strict"),
    KakikaeEntry("戒告", "誡告", "strict"),
    KakikaeEntry("回送", "廻送", "strict"),
    KakikaeEntry("回転", "廻轉", "strict"),
    KakikaeEntry("壊滅", "潰滅", "strict"),
    KakikaeEntry("壊乱", "潰亂", "strict"),
    KakikaeEntry("格闘", "挌鬪", "strict"),
    KakikaeEntry("肝心", "肝腎", "strict"),
    KakikaeEntry("飢餓", "饑餓", "strict"),
    KakikaeEntry("企画", "企劃", "strict"),
    KakikaeEntry("糾弾", "糺彈", "strict"),
    KakikaeEntry("糾明", "糺明", "strict"),
    KakikaeEntry("凶変", "兇變", "strict"),
    KakikaeEntry("強固", "鞏固", "strict"),
    KakikaeEntry("訓戒", "訓誡", "strict"),
    KakikaeEntry("係争", "繫爭", "strict"),
    KakikaeEntry("係属", "繫屬", "strict"),
    KakikaeEntry("険阻", "嶮岨", "strict"),
    KakikaeEntry("研摩", "研磨", "strict"),
    KakikaeEntry("厳然", "儼然", "strict"),
    KakikaeEntry("交歓", "交驩", "strict"),
    KakikaeEntry("鉱業", "礦業", "strict"),
    KakikaeEntry("鉱石", "礦石", "strict"),
    KakikaeEntry("炭鉱", "炭礦", "strict"),
    KakikaeEntry("高騰", "昂騰", "strict"),
    KakikaeEntry("興奮", "昂奮", "strict"),
    KakikaeEntry("広報", "弘報", "strict"),
    KakikaeEntry("高揚", "昂揚", "strict"),
    KakikaeEntry("講和", "媾和", "strict"),
    KakikaeEntry("古跡", "古蹟", "strict"),
    KakikaeEntry("散水", "撒水", "strict"),
    KakikaeEntry("色欲", "色慾", "strict"),
    KakikaeEntry("集荷", "蒐荷", "strict"),
    KakikaeEntry("手跡", "手蹟", "strict"),
    KakikaeEntry("俊才", "駿才", "strict"),
    KakikaeEntry("消夏", "銷夏", "strict"),
    KakikaeEntry("消却", "銷卻", "strict"),
    KakikaeEntry("消沈", "銷沈", "strict"),
    KakikaeEntry("昇叙", "陞敍", "strict"),
    KakikaeEntry("焦燥", "焦躁", "strict"),
    KakikaeEntry("叙情", "抒情", "strict"),
    KakikaeEntry("試練", "試煉", "strict"),
    KakikaeEntry("針術", "鍼術", "strict"),
    KakikaeEntry("真跡", "眞蹟", "strict"),
    KakikaeEntry("伸長", "伸暢", "strict"),
    KakikaeEntry("浸透", "滲透", "strict"),
    KakikaeEntry("侵略", "侵掠", "strict"),
    KakikaeEntry("制御", "制馭", "strict"),
    KakikaeEntry("全壊", "全潰", "strict"),
    KakikaeEntry("専断", "擅斷", "strict"),
    KakikaeEntry("戦没", "戰歿", "strict"),
    KakikaeEntry("死没", "死歿", "strict"),
    KakikaeEntry("病没", "病歿", "strict"),
    KakikaeEntry("倉皇", "蒼惶", "strict"),
    KakikaeEntry("総菜", "惣菜", "strict"),
    KakikaeEntry("掃滅", "剿滅", "strict"),
    KakikaeEntry("族生", "簇生", "strict"),
    KakikaeEntry("阻止", "沮止", "strict"),
    KakikaeEntry("奪略", "奪掠", "strict"),
    KakikaeEntry("嘆願", "歎願", "strict"),
    KakikaeEntry("端座", "端坐", "strict"),
    KakikaeEntry("暖房", "煖房", "strict"),
    KakikaeEntry("暖炉", "煖爐", "strict"),
    KakikaeEntry("丁寧", "叮嚀", "strict"),
    KakikaeEntry("手帳", "手帖", "strict"),
    KakikaeEntry("倒壊", "倒潰", "strict"),
    KakikaeEntry("踏襲", "蹈襲", "strict"),
    KakikaeEntry("背徳", "悖德", "strict"),
    KakikaeEntry("破棄", "破毀", "strict"),
    KakikaeEntry("暴露", "曝露", "strict"),
    KakikaeEntry("破砕", "破摧", "strict"),
    KakikaeEntry("薄幸", "薄倖", "strict"),
    KakikaeEntry("反旗", "叛旗", "strict"),
    KakikaeEntry("反逆", "叛逆", "strict"),
    KakikaeEntry("繁殖", "蕃殖", "strict"),
    KakikaeEntry("筆跡", "筆蹟", "strict"),
    KakikaeEntry("崩壊", "崩潰", "strict"),
    KakikaeEntry("妨害", "妨礙", "strict"),
    KakikaeEntry("放棄", "抛棄", "strict"),
    KakikaeEntry("綿花", "棉花", "strict"),
    KakikaeEntry("模索", "摸索", "strict"),
    KakikaeEntry("野卑", "野鄙", "strict"),
    KakikaeEntry("利口", "悧巧", "strict"),
    KakikaeEntry("離反", "離叛", "strict"),
    KakikaeEntry("輪郭", "輪廓", "strict"),
    KakikaeEntry("連係", "連繫", "strict"),
    KakikaeEntry("連座", "連坐", "strict"),
    KakikaeEntry("連珠", "聯珠", "strict"),
    KakikaeEntry("湾入", "彎入", "strict"),
    # --- Not in the 1956 list, strict tier ---
    KakikaeEntry("付与", "附與", "strict"),
    KakikaeEntry("添付", "添附", "strict"),
    KakikaeEntry("欲望", "慾望", "strict"),
    KakikaeEntry("意欲", "意慾", "strict"),
    KakikaeEntry("貪欲", "貪慾", "strict"),
    KakikaeEntry("禁欲", "禁慾", "strict"),
    KakikaeEntry("座禅", "坐禪", "strict"),
    KakikaeEntry("正座", "正坐", "strict"),
    KakikaeEntry("迂回", "迂廻", "strict"),
    KakikaeEntry("旋回", "旋廻", "strict"),
    KakikaeEntry("比喩", "譬喩", "strict"),
    KakikaeEntry("年配", "年輩", "strict"),
    KakikaeEntry("定年", "停年", "strict"),
    KakikaeEntry("模写", "摸寫", "strict"),
    KakikaeEntry("反復", "反覆", "strict"),
    KakikaeEntry("知者", "智者", "strict"),
    KakikaeEntry("画一", "劃一", "strict"),
    KakikaeEntry("画策", "劃策", "strict"),
    KakikaeEntry("暗黒", "闇黑", "strict"),
    KakikaeEntry("無暗", "無闇", "strict"),
    KakikaeEntry("栄養", "營養", "strict"),
    KakikaeEntry("悲嘆", "悲歎", "strict"),
    KakikaeEntry("感嘆", "感歎", "strict"),
    KakikaeEntry("嘆息", "歎息", "strict"),
    # --- Only in certain senses: both spellings go into the lattice ---
    KakikaeEntry("欲", "慾", "standard", contextual=True),
    KakikaeEntry("一丁", "一挺", "standard", contextual=True),
    KakikaeEntry("恩義", "恩誼", "strict", contextual=True),
    KakikaeEntry("記章", "徽章", "standard", contextual=True),
    KakikaeEntry("奇談", "綺談", "strict", contextual=True),
    KakikaeEntry("教戒", "教誨", "standard", contextual=True),
    KakikaeEntry("硬骨", "鯁骨", "strict", contextual=True),
    KakikaeEntry("更生", "甦生", "strict", contextual=True),
    KakikaeEntry("広大", "宏大", "strict", contextual=True),
    KakikaeEntry("広野", "曠野", "strict", contextual=True),
    KakikaeEntry("散布", "撒布", "strict", contextual=True),
    KakikaeEntry("情義", "情誼", "strict", contextual=True),
    KakikaeEntry("障壁", "牆壁", "strict", contextual=True),
    KakikaeEntry("途絶", "杜絶", "strict", contextual=True),
    KakikaeEntry("蛮族", "蕃族", "strict", contextual=True),
    KakikaeEntry("保育", "哺育", "strict", contextual=True),
    KakikaeEntry("盲動", "妄動", "strict", contextual=True),
    KakikaeEntry("溶解", "鎔解", "strict", contextual=True),
    KakikaeEntry("了解", "諒解", "strict", contextual=True),
    KakikaeEntry("辺境", "邊疆", "strict", contextual=True),
    KakikaeEntry("国連", "國聯", "standard", contextual=True),
    KakikaeEntry("中州", "中洲", "standard", contextual=True),
    KakikaeEntry("名跡", "名蹟", "standard", contextual=True),
)

# Reverse map for seiji -> modern (sorted longest-first at runtime)
SEIJI_KAKIKAE_TO_MODERN: dict[str, str] = {
    e.seiji: e.modern for e in KAKIKAE_ENTRIES if e.seiji != e.modern
}
# Also include alternative traditional forms (e.g. 障碍 -> 障害, 叡智 -> 英知)
SEIJI_KAKIKAE_TO_MODERN.update(
    {
        "障碍": "障害",
        "障碍者": "障害者",
        "辨當": "弁当",
        "花瓣": "花弁",
        "辯護": "弁護",
        "辯論": "弁論",
        "辯解": "弁解",
        "辯明": "弁明",
        "雄辯": "雄弁",
        "能辯": "能弁",
        "多辯": "多弁",
        "大阪辯": "大阪弁",
        "關西辯": "関西弁",
        "辨別": "弁別",
        "辨濟": "弁済",
        "辨償": "弁償",
        "辨識": "弁識",
        # Other pre-war spellings of 書きかえ words
        "智惠": "知恵",
        "臆說": "憶説",
        "辯證法": "弁証法",
        "蛔虫": "回虫",
        "賞讃": "賞賛",
        "讚歎": "賛嘆",
        "彽徊": "低回",
        "觝觸": "抵触",
        "裝釘": "装丁",
        "亢奮": "興奮",
        "伎倆": "技量",
        "制禦": "制御",
        "聯繫": "連係",
        "敍情": "叙情",
        "鎔接": "溶接",
        "鎔岩": "溶岩",
        "熔鑛爐": "溶鉱炉",
        "栖息": "生息",
        "稱讃": "称賛",
        "稱贊": "称賛",
        "悧口": "利口",
        "妨碍": "妨害",
        "廻復": "回復",
        "絕讚": "絶賛",
    }
)


# ---------------------------------------------------------------------------
# 5. Official Unicode Standardized Variation Sequences (StandardizedVariants.txt)
#    for ALL 68 JIS X 0213 Kangxi CJK Compatibility Ideograph glyph variants
#    (U+FA10..U+FA6D) whose canonical Unified CJK base is already 正字.
#    Universally supported by Noto Serif JP, Yu Mincho, Hiragino, HarfBuzz.
# ---------------------------------------------------------------------------
SEIIJI_TO_KOUKI_IVS: dict[str, str] = {
    "侮": "侮\uFE00",  # 侮 (U+FA30)
    "僧": "僧\uFE00",  # 僧 (U+FA31)
    "免": "免\uFE00",  # 免 (U+FA32)
    "勉": "勉\uFE00",  # 勉 (U+FA33)
    "勤": "勤\uFE00",  # 勤 (U+FA34)
    "卑": "卑\uFE00",  # 卑 (U+FA35)
    "喝": "喝\uFE00",  # 喝 (U+FA36)
    "嘆": "嘆\uFE00",  # 嘆 (U+FA37)
    "器": "器\uFE00",  # 器 (U+FA38)
    "塀": "塀\uFE00",  # 塀 (U+FA39)
    "塚": "塚\uFE00",  # 塚 (U+FA10)
    "墨": "墨\uFE00",  # 墨 (U+FA3A)
    "層": "層\uFE00",  # 層 (U+FA3B)
    "悔": "悔\uFE00",  # 悔 (U+FA3D)
    "慨": "慨\uFE00",  # 慨 (U+FA3E)
    "憎": "憎\uFE00",  # 憎 (U+FA3F)
    "懲": "懲\uFE00",  # 懲 (U+FA40)
    "敏": "敏\uFE00",  # 敏 (U+FA41)
    "晴": "晴\uFE00",  # 晴 (U+FA12)
    "暑": "暑\uFE00",  # 暑 (U+FA43)
    "梅": "梅\uFE00",  # 梅 (U+FA44)
    "海": "海\uFE00",  # 海 (U+FA45)
    "渚": "渚\uFE00",  # 渚 (U+FA46)
    "漢": "漢\uFE00",  # 漢 (U+FA47)
    "煮": "煮\uFE00",  # 煮 (U+FA48)
    "猪": "猪\uFE00",  # 猪 (U+FA16)
    "琢": "琢\uFE00",  # 琢 (U+FA4A)
    "益": "益\uFE00",  # 益 (U+FA17)
    "碑": "碑\uFE00",  # 碑 (U+FA4B)
    "社": "社\uFE00",  # 社 (U+FA4C)
    "祈": "祈\uFE00",  # 祈 (U+FA4E)
    "祉": "祉\uFE00",  # 祉 (U+FA4D)
    "祐": "祐\uFE00",  # 祐 (U+FA4F)
    "祖": "祖\uFE00",  # 祖 (U+FA50)
    "祝": "祝\uFE00",  # 祝 (U+FA51)
    "神": "神\uFE00",  # 神 (U+FA19)
    "祥": "祥\uFE00",  # 祥 (U+FA1A)
    "禍": "禍\uFE00",  # 禍 (U+FA52)
    "禎": "禎\uFE00",  # 禎 (U+FA53)
    "福": "福\uFE00",  # 福 (U+FA1B)
    "穀": "穀\uFE00",  # 穀 (U+FA54)
    "突": "突\uFE00",  # 突 (U+FA55)
    "節": "節\uFE00",  # 節 (U+FA56)
    "精": "精\uFE00",  # 精 (U+FA1D)
    "練": "練\uFE01",  # 練 (U+FA57)
    "繁": "繁\uFE00",  # 繁 (U+FA59)
    "署": "署\uFE00",  # 署 (U+FA5A)
    "羽": "羽\uFE00",  # 羽 (U+FA1E)
    "者": "者\uFE00",  # 者 (U+FA5B)
    "臭": "臭\uFE00",  # 臭 (U+FA5C)
    "著": "著\uFE00",  # 著 (U+FA5F)
    "褐": "褐\uFE00",  # 褐 (U+FA60)
    "視": "視\uFE00",  # 視 (U+FA61)
    "諸": "諸\uFE00",  # 諸 (U+FA22)
    "謁": "謁\uFE00",  # 謁 (U+FA62)
    "謹": "謹\uFE00",  # 謹 (U+FA63)
    "賓": "賓\uFE00",  # 賓 (U+FA64)
    "贈": "贈\uFE00",  # 贈 (U+FA65)
    "逸": "逸\uFE01",  # 逸 (U+FA67)
    "都": "都\uFE00",  # 都 (U+FA26)
    "難": "難\uFE00",  # 難 (U+FA68)
    "靖": "靖\uFE00",  # 靖 (U+FA1C)
    "響": "響\uFE00",  # 響 (U+FA69)
    "頻": "頻\uFE00",  # 頻 (U+FA6A)
    "飯": "飯\uFE00",  # 飯 (U+FA2A)
    "飼": "飼\uFE00",  # 飼 (U+FA2B)
    "館": "館\uFE00",  # 館 (U+FA2C)
    "鶴": "鶴\uFE00",  # 鶴 (U+FA2D)
    "廊": "廊\uFE00",  # 廊 (U+F928)
    "朗": "朗\uFE00",  # 朗 (U+F929)
    "虜": "虜\uFE00",  # 虜 (U+F936)
    "欄": "欄\uFE00",  # 欄 (U+F91D)
    "殺": "殺\uFE00",  # 殺 (U+F970)
    "隆": "隆\uFE00",  # 隆 (U+F9DC)
    "類": "類\uFE00",  # 類 (U+F9D0)
}
