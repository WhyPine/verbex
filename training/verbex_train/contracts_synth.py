"""Synthetic contract-style documents (E19).

    python -m verbex_train.contracts_synth --n 20000 --seed 0 --out ../data/synth/contracts.jsonl

Two document types, like the windows a contract pipeline feeds an extractor:

* cover: title, preamble with the date(s) and the parties, recitals, first
  definitions. Fields: the title, a party (generic or by role), the
  agreement date, the effective date, and a few numeric terms.
* law: a run of boilerplate sections containing a governing-law clause,
  with distractor jurisdictions (state of incorporation, venue, notices).

Values are deliberately hard in the ways real contracts are: long
multi-word party names with legal suffixes, all-caps titles with amendment
prefixes, dates in a dozen formats ("the 23rd day of February, 1998",
"9/28/04"), hard line wraps through values, filing headers with their own
dates. Nothing here is copied from CUAD; names and wording are generated.
"""

from __future__ import annotations

import argparse
import json
import random

from .synth import FIRST, LAST, MONTHS, Builder

# --------------------------------------------------------------------------- names
_HEAD = ["Oak", "Blue", "North", "Silver", "Integrity", "Summit", "Pacific", "Atlas", "Meridian", "Harbor", "Granite",
         "Crescent", "Pioneer", "Liberty", "Apex", "Sterling", "Evergreen", "Cobalt", "Keystone", "Redwood", "Horizon",
         "Vanguard", "Beacon", "Cedar", "Falcon", "Orion", "Phoenix", "Sapphire", "Trinity", "Westbrook", "Northstar",
         "Bluewater", "Ironwood", "Clearview", "Highland", "Riverbend", "Lakeshore", "Stonebridge", "Brightline",
         "Copperleaf", "Silverline", "Eastgate", "Goldcrest", "Mapleton", "Seaboard", "Tri-County", "Allied", "United",
         "National", "American", "Global", "Continental", "First", "Premier", "Advanced", "Innovative", "Strategic"]
_MID = ["Capital", "Medical", "Financial", "Energy", "Pharmaceuticals", "Technologies", "Software", "Media",
        "Logistics", "Insurance", "Holdings", "Biosciences", "Semiconductor", "Marine", "Transportation",
        "Communications", "Realty", "Networks", "Foods", "Industries", "Health", "Retail", "Gaming", "Life Insurance",
        "Asset Management", "Investment Advisers", "Short Term Government Fund", "Electric", "Systems", "Solutions",
        "Therapeutics", "Brands", "Entertainment", "Wireless", "Data", "Pipeline", "Mining", "Partners", "Ventures",
        "Laboratories", "Devices", "Distribution", "Services", "Resources", "Financial Services", "Funds Trust"]
_SUFFIX = ["Inc.", "Inc", "Corporation", "Corp.", "LLC", "L.L.C.", "Ltd.", "Limited", "L.P.", "LP", "Co., Ltd.",
           "GmbH", "S.A.", "plc", "N.V.", "Company", "Trust", "Holdings, Inc.", "Group, Inc.", "Pty Ltd", "AG", ""]
_ENTITY = {"Inc.": "corporation", "Inc": "corporation", "Corporation": "corporation", "Corp.": "corporation",
           "LLC": "limited liability company", "L.L.C.": "limited liability company", "L.P.": "limited partnership",
           "LP": "limited partnership", "Trust": "statutory trust"}
STATES = ["Delaware", "New York", "California", "Texas", "Florida", "Nevada", "Illinois", "Massachusetts", "Washington",
          "Georgia", "New Jersey", "Minnesota", "Colorado", "Ohio", "Pennsylvania", "Virginia", "Maryland", "Oregon",
          "North Carolina", "Arizona", "Michigan", "Utah", "Connecticut", "Wisconsin", "Tennessee", "Missouri"]
FOREIGN = ["England and Wales", "Ontario", "British Columbia", "Hong Kong", "Singapore", "the People's Republic of China",
           "Ireland", "the Netherlands", "Germany", "Japan", "Israel", "the Cayman Islands", "Switzerland", "Australia"]
ROLES = [("Licensor", "Licensee"), ("Supplier", "Customer"), ("Distributor", "Company"), ("Seller", "Buyer"),
         ("Provider", "Client"), ("Franchisor", "Franchisee"), ("Consultant", "Client"), ("Party A", "Party B"),
         ("Manufacturer", "Distributor"), ("Sponsor", "Promoter"), ("Reseller", "Vendor"), ("Developer", "Publisher"),
         ("Agent", "Principal"), ("Lender", "Borrower"), ("Adviser", "Fund"), ("Carrier", "Shipper")]


def party_name(r: random.Random) -> str:
    if r.random() < 0.12:  # an individual
        mid = f" {r.choice('ABCDEFGHJKLMNPRSTW')}." if r.random() < 0.5 else ""
        return f"{r.choice(FIRST)}{mid} {r.choice(LAST)}"
    head = r.choice(_HEAD) if r.random() < 0.8 else r.choice(LAST) + r.choice([" & " + r.choice(LAST), " Brothers", ""])
    mids = r.sample(_MID, r.choice([0, 1, 1, 2, 2, 3]))
    name = " ".join([head] + mids)
    if r.random() < 0.1:
        name += r.choice([" (International)", " (USA)", " of America", " Group", " (Asia)"])
    suf = r.choice(_SUFFIX)
    if suf:
        name += ("," if r.random() < 0.3 and not suf.startswith(("Co.", "Holdings", "Group")) else "") + " " + suf
    if r.random() < 0.3:
        name = name.upper()
    return name.rstrip(".") if len(name) > 60 else name


def alias_of(r: random.Random, name: str, role: str) -> str:
    words = [w for w in name.replace(",", "").split() if w[0].isalpha()]
    pick = r.random()
    if pick < 0.45 or len(words) < 2:
        return role
    if pick < 0.75:
        return "".join(w[0] for w in words if w[0].isupper())[:5] or role
    return words[0].title() if not words[0].isupper() else words[0]


# --------------------------------------------------------------------------- titles
_PREFIX = ["", "", "", "", "AMENDED AND RESTATED ", "FIRST AMENDMENT TO ", "SECOND AMENDMENT TO ", "THIRD AMENDMENT TO ",
           "ADDENDUM TO ", "RESTATED "]
_MOD = ["EXCLUSIVE", "NONEXCLUSIVE", "NON-EXCLUSIVE", "MASTER", "STRATEGIC", "VALUE ADDED", "JOINT", "CO-BRANDING",
        "GAS", "MARINE", "SOFTWARE", "TRADEMARK", "PATENT", "TECHNOLOGY", "INTERNATIONAL", "WHOLESALE", "INVESTMENT",
        "NET INVESTMENT INCOME", "UNCONDITIONAL CAPITAL", "WEBSITE", "CONTENT", "DATA", "SUPPLY CHAIN", "IP"]
_CORE = ["DISTRIBUTION", "SUPPLY", "LICENSE", "SERVICES", "OUTSOURCING", "SPONSORSHIP", "COLLABORATION", "MAINTENANCE",
         "RESELLER", "FRANCHISE", "AGENCY", "CONSULTING", "HOSTING", "DEVELOPMENT", "MARKETING", "TRANSPORTATION",
         "JOINT VENTURE", "MANUFACTURING", "ENDORSEMENT", "NON-COMPETITION", "ALLIANCE", "PROMOTION", "SUBADVISORY",
         "TRANSITION SERVICES", "COOPERATION", "PURCHASE", "SERVICING", "LICENSE AND SUPPLY", "DISTRIBUTOR"]


def title(r: random.Random) -> str:
    t = r.choice(_PREFIX) + " ".join(r.sample(_MOD, r.choice([0, 0, 1, 1, 2]))) + " " + r.choice(_CORE)
    t = " ".join(t.split()) + r.choice([" AGREEMENT"] * 6 + [" AND SERVICES AGREEMENT", " CONTRACT", " AGREEMENT"])
    if r.random() < 0.4:
        t = " ".join(w if w in ("AND", "TO", "OF") and i else w.capitalize() if "-" not in w else
                     "-".join(p.capitalize() for p in w.split("-")) for i, w in enumerate(t.split()))
        t = t.replace(" And ", " and ").replace(" To ", " to ").replace(" Of ", " of ").replace("Ip ", "IP ")
    return t[:64].rsplit(" ", 1)[0] if len(t) > 64 else t


# --------------------------------------------------------------------------- dates
def _ord(d: int) -> str:
    return f"{d}{'th' if 10 <= d % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(d % 10, 'th')}"


def date(r: random.Random) -> str:
    y, m, d = r.randint(1990, 2026), r.randint(1, 12), r.randint(1, 28)
    mo = MONTHS[m - 1]
    ab = {"September": r.choice(["Sept.", "Sep.", "Sept"])}.get(mo, mo[:3] + ".")
    return r.choice([
        f"{mo} {d}, {y}", f"{mo} {d:02d}, {y}", f"{mo} {d} {y}", f"{d} {mo} {y}", f"{_ord(d)} {mo} {y}",
        f"{_ord(d)} day of {mo}, {y}", f"{_ord(d)} day of {mo} {y}", f"{m}/{d}/{y}", f"{m}/{d}/{y % 100:02d}",
        f"{m:02d}/{d:02d}/{y}", f"{ab} {d}, {y}", f"{mo} {_ord(d)}, {y}", f"{y}-{m:02d}-{d:02d}"])


def wrap_value(s: str) -> tuple[str, str]:
    """(lead-in words, date) for 'day of' formats so the template reads naturally."""
    return ("this ", s) if "day of" in s else ("", s)


_NUM_WORDS = {3: "three", 5: "five", 7: "seven", 10: "ten", 14: "fourteen", 15: "fifteen", 30: "thirty", 45: "forty-five",
              60: "sixty", 90: "ninety", 120: "one hundred twenty", 180: "one hundred eighty", 1: "one", 2: "two", 4: "four"}


def money(r: random.Random) -> str:
    v = r.choice([r.randint(1, 99) * 1000, r.randint(1, 999) * 10_000, r.randint(10_000, 9_999_999)])
    return r.choice(["$", "US$", "USD ", "$"]) + f"{v:,}" + (".00" if r.random() < 0.3 else "")


# --------------------------------------------------------------------------- text helpers
_FILLER = [
    "WHEREAS, {a} is engaged in the business of developing and marketing {thing};",
    "WHEREAS, {b} desires to obtain certain rights with respect to such {thing} on the terms set forth herein;",
    "WHEREAS, the parties wish to set forth the terms and conditions under which {a} will provide {thing} to {b};",
    "NOW, THEREFORE, in consideration of the mutual covenants and agreements contained herein, and for other good "
    "and valuable consideration, the receipt and sufficiency of which are hereby acknowledged, the parties agree as follows:",
    "1. DEFINITIONS. Capitalized terms used but not defined herein shall have the meanings given in Exhibit A.",
    "\"Affiliate\" means any entity that directly or indirectly controls, is controlled by, or is under common control with a party.",
    "\"Territory\" means {terr}, unless otherwise agreed in writing by the parties.",
    "\"Products\" means the {thing} listed in Schedule 1, as amended from time to time.",
    "\"Confidential Information\" means all non-public information disclosed by either party under this Agreement.",
    "[***] Certain information in this document has been omitted and filed separately with the Securities and "
    "Exchange Commission. Confidential treatment has been requested with respect to the omitted portions.",
]
_THINGS = ["software products", "medical devices", "branded consumer goods", "network equipment", "investment advisory "
           "services", "transportation services", "pharmaceutical compounds", "marketing services", "content",
           "natural gas transportation services", "semiconductor components", "hosting services"]
_SECTIONS = [
    "Notices. All notices shall be in writing and delivered to the addresses set forth on the signature page, or to "
    "such other address as a party may designate by notice.",
    "Assignment. Neither party may assign this Agreement without the prior written consent of the other party, which "
    "consent shall not be unreasonably withheld.",
    "Severability. If any provision of this Agreement is held invalid, the remaining provisions shall remain in full force and effect.",
    "Entire Agreement. This Agreement constitutes the entire agreement between the parties and supersedes all prior "
    "agreements and understandings, whether written or oral.",
    "Counterparts. This Agreement may be executed in counterparts, each of which shall be deemed an original.",
    "Force Majeure. Neither party shall be liable for any delay caused by events beyond its reasonable control.",
    "Waiver. No waiver of any provision shall be effective unless in writing and signed by the waiving party.",
    "Independent Contractors. The parties are independent contractors and nothing herein creates a partnership or joint venture.",
]


def jurisdiction(r: random.Random) -> str:
    return r.choice(STATES) if r.random() < 0.75 else r.choice(FOREIGN)


def hard_wrap(text: str, r: random.Random) -> str:
    """Replace some spaces with newlines (same byte length, so spans stay valid)."""
    if r.random() < 0.35:
        return text
    out, col, width = list(text), 0, r.randint(55, 95)
    for i, ch in enumerate(out):
        col = 0 if ch == "\n" else col + 1
        if ch == " " and col >= width:
            out[i], col = "\n", 0
    return "".join(out)


# --------------------------------------------------------------------------- documents
def _schema(r, keys, descs, typ="string", fmt=None):
    key = r.choice(keys)
    s = {"type": typ}
    if fmt:
        s["format"] = fmt
    if r.random() < 0.8:
        s["description"] = r.choice(descs)
    return key, s


def cover(r: random.Random) -> dict:
    b = Builder()
    roles = r.choice(ROLES)
    names = [party_name(r), party_name(r)]
    if r.random() < 0.15:
        names.append(party_name(r))
    role_of = list(roles) + ["Guarantor"]
    aliases = [alias_of(r, n, role_of[i]) for i, n in enumerate(names)]
    generic_party = r.random() < 0.5
    role_i = r.randrange(2)
    if not generic_party:  # the text must name the asked-for role
        aliases[role_i] = role_of[role_i]
    t = title(r)
    d_made, d_eff = date(r), date(r)
    eff_mode = r.choice(["same", "same", "separate", "none", "none", "later"])
    spans: dict[str, list] = {"title": [], "parties": [[] for _ in names], "aliases": [[] for _ in names],
                              "made": None, "eff": None, "term": None, "notice": None, "fee": None}

    if r.random() < 0.4:  # filing header with a distractor date
        b.lit(r.choice(["Source: ", "EX-10.", "Exhibit 10."]) + f"{r.randint(1, 40)}" +
              r.choice(["", f" {party_name(r).upper()}, 10-K, {date(r)}", f" filed {date(r)}"]) + "\n\n")
    if r.random() < 0.3:
        b.lit(r.choice(["EXHIBIT 10.", "Exhibit 10."]) + f"{r.randint(1, 40)}\n\n")
    if r.random() < 0.2:
        b.lit("CONFIDENTIAL TREATMENT REQUESTED\n\n")
    spans["title"].append(b.val(t))
    b.lit("\n\n")
    if r.random() < 0.3:
        b.lit("between\n\n")
        spans["parties"][0].append(b.val(names[0]))
        b.lit("\n\nand\n\n")
        spans["parties"][1].append(b.val(names[1]))
        b.lit("\n\n" + r.choice(["Dated ", "Dated as of ", ""]))
        spans.setdefault("made_alts", []).append(b.val(d_made))
        b.lit("\n\n")

    # Preamble
    b.lit(r.choice(["This ", "THIS "]))
    spans["title"].append(b.val(t if r.random() < 0.6 else t.title().replace(" And ", " and ").replace(" To ", " to ")))
    b.lit(r.choice([" (the \"Agreement\")", " (this \"Agreement\")", ""]) + r.choice(
        [" is made and entered into ", " is entered into ", " is made ", ", dated ", " is made and entered into effective "]))
    lead, dm = wrap_value(d_made)
    b.lit(r.choice(["as of ", "on ", ""]) + lead if not lead else lead)
    spans["made"] = b.val(dm)
    if eff_mode == "same":
        b.lit(r.choice([" (the \"Effective Date\")", " (\"Effective Date\")", " (the \"Execution Date\")"
                        if r.random() < 0.2 else " (the \"Effective Date\")"]))
        spans["eff"] = spans["made"]
    elif eff_mode == "separate":
        b.lit(r.choice([" and effective as of ", ", to be effective ", " with effect from "]))
        spans["eff"] = b.val(d_eff)
    b.lit(r.choice([" by and between ", ", by and among ", " between "]))
    for i, n in enumerate(names):
        if i:
            b.lit(", and " if i == len(names) - 1 else ", ")
        spans["parties"][i].append(b.val(n))
        suf = next((v for k, v in _ENTITY.items() if n.endswith(k)), None)
        if r.random() < 0.85:
            j = jurisdiction(r)
            b.lit(f", a {j} {suf or r.choice(['corporation', 'company'])}" if r.random() < 0.8 else f", organized under the laws of {j}")
        if r.random() < 0.4:
            b.lit(f", with its principal place of business at {r.randint(10, 9999)} {r.choice(_HEAD)} "
                  f"{r.choice(['Street', 'Avenue', 'Boulevard', 'Road', 'Drive'])}, {r.choice(['Austin', 'Boston', 'San Jose', 'Toronto', 'Dublin', 'Denver', 'Palo Alto'])}")
        b.lit(" (")
        if r.random() < 0.5:
            b.lit("hereinafter ")
        b.lit("\"")
        spans["aliases"][i].append(b.val(aliases[i]))
        b.lit("\")")
    b.lit(".\n\n")
    if eff_mode == "later":
        b.lit(r.choice(["This Agreement shall become effective on ", "The term of this Agreement shall commence on ",
                        "The \"Effective Date\" shall be "]))
        spans["eff"] = b.val(d_eff)
        b.lit(".\n\n")

    a, c = aliases[0], aliases[1]
    for _ in range(r.randint(2, 6)):
        b.lit(r.choice(_FILLER).format(a=a, b=c, thing=r.choice(_THINGS), terr=r.choice(STATES + FOREIGN)) + "\n\n")
    if r.random() < 0.5:
        n = r.choice([1, 2, 3, 5, 7, 10])
        b.lit("2. TERM. This Agreement shall continue for an initial term of " + _NUM_WORDS[n] + " (")
        spans["term"] = b.val(str(n))
        b.lit(f") year{'s' if n > 1 else ''}, and shall renew automatically unless terminated.\n\n")
    if r.random() < 0.5:
        n = r.choice([10, 14, 15, 30, 45, 60, 90, 120, 180])
        b.lit(f"Either party may terminate this Agreement upon {_NUM_WORDS[n]} (")
        spans["notice"] = b.val(str(n))
        b.lit(") days' prior written notice to the other party.\n\n")
    if r.random() < 0.4:
        b.lit(f"3. FEES. {c} shall pay {a} " + r.choice(["a fee of ", "an annual fee of ", "the sum of "]))
        spans["fee"] = b.val(money(r))
        b.lit(r.choice([" within thirty days of invoice.", ", payable quarterly in arrears.", "."]) + "\n\n")
    if r.random() < 0.4:
        b.lit(f"A copy of the {r.choice(['Prior', 'Original', 'Existing'])} Agreement dated {date(r)} is attached as Exhibit B.\n")

    text = b.text()
    labels, props = {}, {}

    def add(keys, descs, value_spans, typ="string", fmt=None, alts=None):
        key, s = _schema(r, keys, descs, typ, fmt)
        if key in props:
            return
        props[key] = s
        if value_spans:
            labels[key] = {"span": value_spans[0], "alts": sorted(value_spans + (alts or []))}
        else:
            labels[key] = None

    add(["document_name", "agreement_title", "title", "contract_name", "agreement_name", "document_title"],
        ["Title of the agreement", "Name of the contract", "Agreement title", "Document name"], spans["title"])
    if generic_party:
        allp = [s for p in spans["parties"] for s in p]
        add(["party", "parties", "contracting_party", "party_name", "counterparty"],
            ["A party to the agreement", "Name of a contracting party", "One of the parties"],
            allp, alts=[s for a_ in spans["aliases"] for s in a_])
    else:
        i = role_i
        add([role_of[i].lower().replace(" ", "_"), role_of[i].lower().replace(" ", "_") + "_name"],
            [f"The {role_of[i].lower()}", f"Name of the {role_of[i].lower()}", f"Party acting as {role_of[i]}"],
            spans["parties"][i])
    add(["agreement_date", "date_signed", "execution_date", "contract_date", "dated"],
        ["Date the agreement was made or signed", "Execution date", "Date of the agreement"],
        [spans["made"]] if spans["made"] else [], fmt="date" if r.random() < 0.3 else None, alts=spans.get("made_alts"))
    add(["effective_date", "start_date", "commencement_date", "effective_as_of"],
        ["Date the agreement takes effect", "When the contract starts", "Effective date"],
        [spans["eff"]] if spans["eff"] else [], fmt="date" if r.random() < 0.3 else None)
    for k, keys, descs, typ in (("term", ["term_years", "initial_term_years"], ["Initial term in years"], "integer"),
                                ("notice", ["notice_days", "termination_notice_days"], ["Days of notice to terminate"], "integer"),
                                ("fee", ["fee", "fee_amount", "contract_value"], ["Fee payable under the agreement"], "number")):
        if r.random() < 0.35:
            add(keys, descs, [spans[k]] if spans[k] else [], typ=typ)
    keys = list(props)
    r.shuffle(keys)
    return {"text": hard_wrap(text, r), "schema": {"type": "object", "properties": {k: props[k] for k in keys}},
            "labels": labels, "domain": "contract_cover"}


def law(r: random.Random) -> dict:
    b = Builder()
    sec = r.randint(5, 25)
    has = r.random() < 0.8
    span = None
    secs = r.sample(_SECTIONS, r.randint(3, 6))
    at = r.randint(0, len(secs))
    j = jurisdiction(r)
    for i in range(len(secs) + 1):
        if i == at and has:
            b.lit(f"{sec}.{i + 1} Governing Law. " if r.random() < 0.7 else f"{sec}.{i + 1} GOVERNING LAW; JURISDICTION. ")
            b.lit(r.choice([
                "This Agreement shall be governed by and construed in accordance with the laws of ",
                "This Agreement and all disputes arising hereunder shall be governed by the laws of ",
                "The validity, interpretation and performance of this Agreement shall be governed by the laws in force in ",
                "This Agreement shall be interpreted under and governed by the internal laws of "]))
            pre = r.choice(["the State of ", "the Commonwealth of ", ""]) if j in STATES else r.choice(["", "the Province of "] if j in ("Ontario", "British Columbia") else [""])
            b.lit(pre)
            span = b.val(j)
            b.lit(r.choice([", without regard to its conflict of laws principles.", ", excluding its choice of law rules.", ".",
                            " (other than the United Nations Convention on Contracts for the International Sale of Goods)."]))
            if r.random() < 0.6:
                venue = r.choice(STATES) if r.random() < 0.6 else j
                b.lit(f" Each party submits to the exclusive jurisdiction of the state and federal courts located in "
                      f"{r.choice(['New Castle County', 'Santa Clara County', 'New York County', 'Cook County', 'the City of'])}, {venue}.")
            b.lit("\n\n")
        if i < len(secs):
            b.lit(f"{sec}.{i + 1 + (i >= at and has)} " + secs[i])
            if "Notices" in secs[i] and r.random() < 0.5:
                b.lit(f" If to {party_name(r)}: {r.randint(10, 9999)} Main Street, {r.choice(['Wilmington', 'Reno', 'Dallas'])}, {r.choice(STATES)}.")
            b.lit("\n\n")
    key, s = _schema(r, ["governing_law", "jurisdiction", "governing_jurisdiction", "applicable_law", "law"],
                     ["Jurisdiction whose law governs the agreement", "Governing law", "Which state's law applies"])
    labels = {key: {"span": span, "alts": [span]} if span else None}
    props = {key: s}
    if r.random() < 0.3:
        k2, s2 = _schema(r, ["venue", "forum"], ["Courts with jurisdiction over disputes"])
        props[k2] = s2
        labels[k2] = {"ignore": True}
    return {"text": hard_wrap(b.text(), r), "schema": {"type": "object", "properties": props}, "labels": labels,
            "domain": "contract_law"}


def dataset(n: int, seed: int) -> list[dict]:
    r = random.Random(seed)
    return [cover(r) if r.random() < 0.65 else law(r) for _ in range(n)]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    with open(args.out, "w", encoding="utf-8") as f:
        for rec in dataset(args.n, args.seed):
            f.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    main()
