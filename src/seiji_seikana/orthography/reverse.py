"""Deterministic Reverse Modernizer (正字・正仮名 → 新字体・現代仮名遣い).

Core insight:
- Forward (現代 -> 正字・正仮名) is 1-to-many (ambiguous, requires neural context).
- Reverse (正字・正仮名 -> 現代) is many-to-1 (nearly deterministic!).

This module serves TWO critical roles in the architecture:
1. Data Engine: converts millions of authentic pre-1946 Japanese sentences into
   synthetic modern inputs paired with their gold historical targets.
2. Inference Verifier: enforces the round-trip invariant
   `seiji_to_modern(model(x)) == x` to catch and eliminate neural hallucinations.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from seiji_seikana.orthography.kana_tables import (
    JION_DIPHTHONG_RULES,
    MODERN_KEEP_YOTSUGANA_SET,
    REKISHI_LEXICAL_TO_MODERN,
)
from seiji_seikana.orthography.kanji_tables import SEI_TO_SHIN, SEIJI_KAKIKAE_TO_MODERN
from seiji_seikana.orthography.projections import strip_ivs

# Load full fused SEI_TO_SHIN (412+ entries incl. Mozc & Kanjigen5) if built
_MASTER_KANJI_PATH = Path(__file__).resolve().parents[3] / "data" / "processed" / "master_kanji_tables.json"
if _MASTER_KANJI_PATH.exists():
    _SEI_TO_SHIN_FULL: dict[str, str] = {
        **SEI_TO_SHIN,
        **json.loads(_MASTER_KANJI_PATH.read_text(encoding="utf-8"))["sei_to_shin"],
    }
else:
    _SEI_TO_SHIN_FULL = dict(SEI_TO_SHIN)

# ---------------------------------------------------------------------------
# Compiled patterns for kanji & compound modernization
# ---------------------------------------------------------------------------
_KAKIKAE_KEYS_SORTED = sorted(SEIJI_KAKIKAE_TO_MODERN.keys(), key=len, reverse=True)
_KAKIKAE_RE = re.compile("|".join(re.escape(k) for k in _KAKIKAE_KEYS_SORTED))


_KJ = "一-龥々"
_END = (
    r"(?=と|か(?!い)|が|よ|ね|な(?!ず)|も|ぜ|ぞ|さ|で|や(?=う)|[じぢ][ゃや]|[、。」』！？…―）\s]|$)"
)
# verb kanji + the left neighbours that make it a 漢語 instead: 社会は, 銀行へ, 学問へ, 意味は, 今回は
_L = {
    x[0]: x[1:]
    for x in ["会社機教協大国集議都総員再面", "行銀旅実進流犯急修一同興暴航", "問質疑訪学", "通交普", "食朝昼夕洋", "歌短和詩校唱", "味意興趣風一", "合場試組都具割総結", "使天行", "習学慣風", "負勝", "失過損紛", "養教栄", "償補代", "労苦疲", "争戦競論闘", "装服", "戦作挑大", "向方傾意", "願志", "疑懐嫌", "代時世現近古年今", "変大事急激", "教仏宗儒説", "交外", "関機玄", "障故", "触感接", "加増", "備準設予", "数人点少多", "答問応返回", "勢大情姿", "類種書人衣分", "称名愛", "回今毎前次初一二三数何"]
}


def _st(chars: str, multi: str = "") -> str:
    return (
        "(?:"
        + "|".join([*multi.split(), *(f"(?<![{_L[c]}]){c}" if c in _L else c for c in chars)])
        + ")"
    )


_YO = _st(
    "思言云謂買使遣洗戦闘笑違合会逢遇遭拾扱行願疑従随失習倣通迷誘歌唄謡救縫食喰吸構用問追負添沿舞這酔覆養補償雇祝呪揃狙払貰伺窺敬競憩漂煩患奪庇担荷賄繕労慕嫌厭拒争匂装伴誓請乞恋潤賑整飼結纏培罵奮震占商襲狂損向了憂想",
    "手伝 振る 向か 逆ら 仕舞 味わ 賑わ",
)
_RA = _st("終変代替換加備伝携教関障触交賜")
_SI = _st(
    "教考答数支伝迎捕捉唱抱備整鍛控与添訴堪耐変替代換加構押抑携貯蓄従称準仕衰終拵例譬喩震顫湛応具供敢讃誂揃叶適違浚和憂副調交",
    "捕ら 押さ",
)
_A2O = {"か": "こ", "さ": "そ", "た": "と", "ま": "も", "ば": "ぼ", "ら": "ろ"}
# X|う… across a word boundary (見て|うれしい); a following digraph (りう|ちゃう) is always 字音
_NU = r"(?:(?=[ぁ-ん][ゃゅょ])|(?!れ(?![きう])|ま(?!つ|で)|な[ずづがだじ]|た[ふうひいはわっへえ]|と(?:うと|まし|んじ)|ち(?!く|つ)|つ(?!う)|ご[くきかけご]|そ(?![うくつ])|え(?![んいき])|へ(?![いん])|る(?!い)|[ずづんぬっ]|め(?!い|ん)|ろ[うつたこ]|ぐ[いひ]|み(?!ん|つ)|む(?!る)|し(?:ろ|な[ふはひへっつ])|け(?![いんう])|く(?![わうつんしさ])|か(?:[ぶべびがれ]|ん[でだ]|ば[なぬねん]|つに|うか)|ら(?![いう])|さ(?:ん[くさ]|ぎ)|す[いくめらぐっつ一-龥]|せ[ろるた]|ば[ふうはわひい]))"
_STEMS = [
    (re.compile(p), r)
    for p, r in (
        (r"(?<![はほやよこそとどもりゅゃょ])うへ(?!と[へこ]|い[きた]|[んた])", "うえ"),
        (r"(?<=に)よふ(?!け)", "よう"),
        (rf"({_YO})はう{_NU}", r"\1おう"),
        (rf"(?<=[{_KJ}])はう(?=[、。」！…─]|と(?!うと)|か(?![つうがべんれ])|$)", "おう"),
        (
            rf"(?<=[{_KJ}])(?<![何誰幾確静向彼我僕君俺])([かさたまばら])う{_END}",
            lambda m: _A2O[m[1]] + "う",
        ),
        (rf"(?<=[泳急脱注稼防継接騒漕仰塞担研嗅])がう{_END}", "ごう"),
        (rf"(?<=[死逝])なう{_END}", "のう"),
        (rf"([だたあや]|な[かさ]|[ぁ-ん]か)らう{_END}", r"\1ろう"),
        (r"(味|賑)は(?=[ふひはへっつせされ])", r"\1わ"),
        (r"危ふ", "危う"),
        (rf"({_YO}|味|伝)ふ", r"\1う"),
        (rf"({_YO}|{_st('勢幸災禍類互')}|味|伝)ひ(?!と[つり]|ど[いく])", r"\1い"),
        (
            rf"({_YO})は(?=な(?:[いくけさき]|か[っつろ])|ず(?!っと)|[ぬれん]|せ(?!い)|る(?!か)|ば(?!ら|か)|ざ[るり]|し[いくかげさき])",
            r"\1わ",
        ),
        (rf"({_RA})は(?=[るりられっろ]|つ[てた])", r"\1わ"),
        (r"(現|表|交)は(?=す(?!べ|ぐ)|し[てたまな、]|さ[なずれ]|[せれ]|そう)", r"\1わ"),
        (r"合は(?=[させし])", "合わ"),
        (r"([言云謂])へ(?=、)", r"\1え"),
        (
            rf"({_YO})へ(?=[ばるれてた]|ど(?!う|こ)|な[いくか]|ま[すせ]|よ[う。！」]|[！」])",
            r"\1え",
        ),
        (rf"({_SI})へ", r"\1え"),
        (r"([ちぢ][ゃや])はう", r"\1おう"),
        (r"([ちぢ][ゃや])ふ(?=[のよねかわぞとけなんこもはだ、。！？」]|$)", "\\1\0う"),
        (r"([ちぢ][ゃや])ひ(?=[またそな、])", r"\1い"),
        (r"([ちぢ][ゃや])は(?=[なずぬれ])", r"\1わ"),
        (r"([ちぢ][ゃや])へ(?=[ばる、。！？」よ]|$)", r"\1え"),
        (r"わしづかみ", "わし\0づかみ"),
        (r"([とこ])ほ(?=[いくるりらっつすさせれざろ]|し[てたまな、]|か[らっ])", r"\1お"),
    )
]
# word-boundary guards for the existing tables: ありうる, 見てうれしい, 町へうつる, 知らないはず, 何かひとつ, なほど
_RIGHT = {
    "う": _NU,
    "ふ": r"(?:(?=[ぁ-ん][ゃゅょ])|(?![れるりらえさみんたせっつうゆ]|け(?!ふ)|か[れいくっ]|く(?!わ)|だ(?!け|ら|ろ|っ|と)))",
    "へ": "(?!ん)",
    "ひ": r"(?!と[つり月びがはをのもに]|ど[いく]|[らきるげざっょゃ])",
    "ほ": r"(?![どかんうしめゑえ])",
}
_KF = r"(?=がく|[しじきりちひび][ゃゅょ]|[ゐい]ん|きん|くわ|か[んい]|もん|よく|ねん|せ[きんつ]|こく|ごく|さん|ぞく|はつ|たい|けん|$|[をがはの、。」])"  # 集 接 入 立: にふがく, not 手にふれる
_OWN = {
    "さう": "(?!まく|れし)",
    "やう": "",
    "しまう": "(?![たて])",
    "ちまう": "(?![たて])",
    "しふ": _KF,
    "せふ": _KF,
    "にふ": _KF,
    "りふ": _KF,
    "強ひ": "",
    "しまふ": "",
    "いひ": r"(?![とどもらろるきげざじふょゃっえさ](?!う))",
    "いふ": r"(?!り[をはが]|う|く[をは]|た[つりた]|る[いく]|[ねえさゆみ])",
    "えう": r"(?![るれまち]|た[ふう])",
}
_P = "のをがはにでもとへやてう"
_KW = {
    "くわい": "かい",
    "くわん": "かん",
    "くわつ": "かつ",
    "ぐわい": "がい",
    "ぐわん": "がん",
    "ぐわつ": "がつ",
    "くわ": "か",
    "ぐわ": "が",
    "くゎ": "か",
    "ぐゎ": "が",
}
_AU = {
    a + "う": o + "う"
    for a, o in zip("あかがさざただなはばぱまやらわを", "おこごそぞとどのほぼぽもよろおお")
}  # au > ō
_WO = r"(?:(?<=[をもはにがとでてのやかばりきくっ、。「『（\s…―])|^)"


def _guard(k: str) -> str:
    left = (
        _WO
        if k[0] == "を" or k[:2] == "こは"
        else r"(?:(?<=[にへをがてでもとしく、。「『])|^)"
        if k[:2] == "はひ"
        else rf"(?<![いなたしらかさまるごよびむばわやきじ{_KJ}])(?<!にく)"
        if k[:2] == "いは"
        else {
            "とをか": "(?<![こひあ])",
            "けふ": "(?<![だわぬさ])",
            "たまへ": "(?<!あ)",
            "たう": "(?<!ま)",
            "たうとう": "(?<!ま)",
            "こらへ": "(?<![そこ])",
            "やう": "(?<!や)",
            "かう": "(?<![向何誰])",
            "わう": "(?<![味賑])",
            "がう": "(?<![ちたかねま])",
            "はう": f"(?<![{_KJ}])",
        }.get(k, "")
    )
    if k[-1] == "ゎ" or k in ("くわう", "ぐわう") or (k[-2:] == "ゃう" and k[0] not in "ちぢじ"):
        return k  # never straddles two words
    if k in _KW:
        if len(k) == 3 and k[0] == "く":
            return rf"(?<![ごとすよなたく]){k}"
        return rf"(?:(?<![ぁ-ん{_KJ}])|(?<=[{_P}んっ])|(?<=[けせてれえめさたかだざば]い)){k}" + (
            "(?!け|よ|ら|る|り|た[しっ])" if k == "くわ" else "(?!し[いくさ])"
        )
    if k in _OWN:
        return left + k + _OWN[k]
    return (
        left
        + re.escape(k)
        + (
            ""
            if k[:3] in ("でせう", "ませう", "だらう", "いふま") or len(k) > 3
            else _RIGHT.get(k[-1], "")
        )
    )


_MORE = ["たうとう:とうとう", "しまう:しまう", "せりふ:せりふ", "いきほひ:いきおい", "ほのほ:ほのお", "ちひさ:ちいさ", "たぐひ:たぐい", "うれひ:うれい", "ふさはし:ふさわし", "さはやか:さわやか", "やはらか:やわらか", "ばうず:ぼうず", "らうか:ろうか", "らふそく:ろうそく", "はうき:ほうき", "たうげ:とうげ", "だうぐ:どうぐ", "ゆくへ:ゆくえ", "もよほ:もよお", "よそほ:よそお", "いきどほ:いきどお", "いとほし:いとおし", "やをら:やおら", "しをれ:しおれ", "しをら:しおら", "あうぎ:おうぎ", "あふぎ:おうぎ", "あふひ:あおい", "あふぐ:あおぐ", "たふと:とうと", "たふれ:たおれ", "おまへ:おまえ", "てまへ:てまえ", "まへに:まえに", "まへを:まえを", "まへは:まえは", "あはせ:あわせ", "かへる:かえる", "かへり:かえり", "かへら:かえら", "かへっ:かえっ", "かへて:かえて", "かへす:かえす", "かへし:かえし", "かはが:かわが", "かはを:かわを", "はへを:はえを", "あはの:あわの", "をかし:おかし", "をさな:おさな", "をしい:おしい", "をとめ:おとめ", "をぢ:おじ", "をばさ:おばさ", "をんど:おんど", "をのの:おのの", "をさめ:おさめ", "おへる:おえる", "おへな:おえな", "たへる:たえる", "たへて:たえて", "はうが:ほうが", "はうを:ほうを", "はうは:ほうは", "はうに:ほうに", "はうへ:ほうへ", "はうの:ほうの", "かんがへ:かんがえ", "こたへ:こたえ", "あたへ:あたえ", "とらへ:とらえ", "ささへ:ささえ", "むかへ:むかえ", "そなへ:そなえ", "かぞへ:かぞえ", "かかへ:かかえ", "となへ:となえ", "つたへ:つたえ", "ひかへ:ひかえ", "たとへ:たとえ", "ふるへ:ふるえ", "かなへ:かなえ", "そろへ:そろえ", "こしらへ:こしらえ", "つかまへ:つかまえ", "まちがへ:まちがえ", "うったへ:うったえ", "たくはへ:たくわえ", "ひるがへ:ひるがえ", "よみがへ:よみがえ", "つくろひ:つくろい", "つくろふ:つくろう", "うかがひ:うかがい", "うかがふ:うかがう", "うかがは:うかがわ", "ただよひ:ただよい", "ただよふ:ただよう", "ほほゑ:ほほえ", "つひに:ついに", "もらへ:もらえ", "しまへ:しまえ", "つかへ:つかえ", "わらへ:わらえ", "こらへ:こらえ", "あつらへ:あつらえ", "たまへ:たまえ", "きらひ:きらい", "たましひ:たましい", "まがひ:まがい", "いはひ:いわい", "うつろふ:うつろう", "あたふ:あたう", "はひる:はいる", "はひり:はいり", "はひっ:はいっ", "はひつ:はいっ", "はひら:はいら", "はひれ:はいれ", "こはい:こわい", "こはく:こわく", "こはが:こわが", "こはし:こわし", "こはれ:こわれ", "こだは:こだわ", "かはい:かわい", "せはし:せわし", "きはめ:きわめ", "しはがれ:しわがれ", "ふはふは:ふわふわ", "はづれ:はずれ", "はづし:はずし", "はづす:はずす", "いたづら:いたずら", "わづらは:わずらわ", "わづらひ:わずらい", "わづらふ:わずらう", "わづらへ:わずらえ", "どほり:どおり", "をつと:おっと", "をっと:おっと", "をかす:おかす", "をかさ:おかさ", "をしみ:おしみ", "をめく:おめく", "をめい:おめい", "いへば:いえば", "いへな:いえな", "いへま:いえま", "いへよ:いえよ", "ゆふべ:ゆうべ", "ゆふが:ゆうが", "わりあひ:わりあい", "きあひ:きあい", "ずまひ:ずまい", "たまふ:たまう", "ふるまはう:ふるまおう", "ちまう:ちまう"]
_LEXICAL = REKISHI_LEXICAL_TO_MODERN | dict(x.split(":") for x in _MORE)
_TABLE = (
    _AU
    | {k: v for k, v in JION_DIPHTHONG_RULES if k[-1] not in "ゎわ"}
    | _KW
    | {"くわう": "こう", "ぐわう": "ごう"}
    | _LEXICAL
)
_KANA = re.compile(
    "|".join(_guard(k) for k in sorted(_TABLE, key=len, reverse=True))
)  # one pass: no rule sees another rule's output


# 現代仮名遣い(1986) 第2の5: 二語の連合 keeps ぢ/づ; いなずま・きずな・さかずき・うなずく class is ず
_KEEP = MODERN_KEEP_YOTSUGANA_SET
_ZU = re.compile(
    r"[つ個本枚人回度日分し]づつ|さかづき|ほおづき|うなづ|おとづれ|つまづ|ひざまづ|ぬかづ|かしづ|なかんづく|いなづま|きづな|みみづく"
)

# Pre-war large sokuon in clear verbal/adverbial endings (言つて -> 言って, 思つた -> 思った)
#    Careful: only apply when explicitly converting pre-war LARGE sokuon input.
_LARGE_SOKUON_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"(?<=[一-龥ぁ-ん])つ(?=て|た|ち|ちゃ|ちや)"), "っ"),
)


def modernize_kanji(text: str, *, reverse_kakikae: bool = True) -> str:
    """Convert 正字 / 康熙字典体 / 書きかえ kanji -> modern 新字体 (many-to-1)."""
    out = strip_ivs(text)
    if reverse_kakikae:
        out = _KAKIKAE_RE.sub(lambda m: SEIJI_KAKIKAE_TO_MODERN[m.group(0)], out)
    out = "".join(_SEI_TO_SHIN_FULL.get(ch, ch) for ch in out)
    return out


def _modernize_yotsugana_preserving_exceptions(t: str) -> str:
    t = _ZU.sub(lambda m: m[0].replace("づ", "ず"), t)
    keep = {i for k in _KEEP for m in re.finditer(k, t) for i in range(m.start(), m.end())}
    return "".join(c if i in keep else {"ぢ": "じ", "づ": "ず"}.get(c, c) for i, c in enumerate(t))


def modernize_kana(
    text: str, *, normalize_large_sokuon: bool = False, modernize_katakana: bool = True
) -> str:
    out = text
    for pat, rep in _STEMS:
        out = pat.sub(rep, out)
    out = _KANA.sub(lambda m: _TABLE[m[0]], out).replace("ゐ", "い").replace("ゑ", "え")
    if modernize_katakana:
        out = out.replace("ヰ", "イ").replace("ヱ", "エ")
    out = _modernize_yotsugana_preserving_exceptions(out).replace(
        "\0", ""
    )  # \0 shields ちゃう from ちゃう→ちょう
    if normalize_large_sokuon:
        for pat, rep in _LARGE_SOKUON_PATTERNS:
            out = pat.sub(rep, out)
    return out


def seiji_to_modern(
    text: str,
    *,
    reverse_kakikae: bool = True,
    normalize_large_sokuon: bool = False,
    modernize_katakana: bool = True,
) -> str:
    """Full deterministic Reverse Modernizer: 正字・正仮名 -> 新字体・現代仮名遣い."""
    out = modernize_kanji(text, reverse_kakikae=reverse_kakikae)
    out = modernize_kana(
        out,
        normalize_large_sokuon=normalize_large_sokuon,
        modernize_katakana=modernize_katakana,
    )
    return out
