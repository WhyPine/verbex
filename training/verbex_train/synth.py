"""Procedural multi-domain extraction data with exact byte-span labels.

Purpose: a controlled testbed for the research questions in DESIGN.md §9 before
real (teacher-labelled) data exists. Five domains, each with schema-key
synonyms, varied value formats, form/prose/compact layouts, absent fields
(null labels), same-kind distractors ("Subtotal" next to "Total"), arrays,
enums and booleans. The `job` domain is held out entirely to measure
zero-shot generalization to unseen schemas.

Every label is recorded while the text is built, so spans are exact by
construction (no alignment step, no ambiguity).
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Callable

TRAIN_DOMAINS = ["invoice", "contact", "event", "shipment"]
HELDOUT_DOMAINS = ["job"]

# ---------------------------------------------------------------------------
# Value vocabularies
# ---------------------------------------------------------------------------
FIRST = ["Ana", "Bo", "Chen", "Dana", "Eli", "Fatima", "Goran", "Hana", "Ivo", "Jun", "Kofi", "Lena", "María",
         "Noah", "Olga", "Priya", "Quinn", "Rafael", "Sora", "Tomás", "Uma", "Viktor", "Wen", "Yusuf", "Zoë"]
LAST = ["Ito", "Diaz", "Novak", "Okafor", "Smith", "Weber", "Kim", "Rossi", "Haddad", "Berg", "Müller", "Nguyen",
        "Silva", "Kowalski", "Andersen", "Patel", "O'Brien", "Yamamoto", "Costa", "Fischer"]
COMPANY = ["ACME Corp", "Initech", "Globex Ltd", "Umbrella GmbH", "Stark Industries", "Wayne Logistics",
           "Northwind Traders", "Contoso", "Hooli", "Vandelay Imports", "Soylent Co", "Tyrell Systems",
           "Café Lumière SARL", "Nakamura KK", "Blue Harbor Inc"]
CITY = ["Lyon", "Osaka", "Lagos", "Quito", "Oslo", "Perth", "Austin", "Porto", "Graz", "Accra", "Denver",
        "Kraków", "São Paulo", "Montréal", "Seoul", "Nairobi", "Leeds", "Hamburg"]
COUNTRY = ["France", "Japan", "Nigeria", "Ecuador", "Norway", "Australia", "USA", "Portugal", "Austria", "Ghana",
           "Poland", "Brazil", "Canada", "South Korea", "Kenya", "UK", "Germany"]
PRODUCT = ["Widget", "Gadget", "Sprocket", "USB-C cable", "Desk lamp", "Ergonomic chair", "Toner cartridge",
           "Consulting hour", "Annual license", "Shipping fee", "Monitor arm", "Label printer"]
TITLES = ["Data Engineer", "Account Manager", "Nurse Practitioner", "Product Designer", "Site Reliability Engineer",
          "Warehouse Supervisor", "Financial Analyst", "Head of Sales", "Research Scientist", "Line Cook"]
VENUES = ["Grand Hall", "Riverside Arena", "The Loft", "Convention Center West", "Studio 9", "Harbor Pavilion"]
EVENTS = ["DataConf", "Spring Gala", "Rust Meetup", "Jazz Night", "Pottery Workshop", "AI Summit", "Founders Breakfast"]

MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
          "November", "December"]


def r_name(r):
    return f"{r.choice(FIRST)} {r.choice(LAST)}"


def r_date(r):
    y, m = r.randint(2019, 2027), r.randint(1, 12)
    d = r.randint(1, 28)
    fmt = r.randrange(5)
    if fmt == 0:
        return f"{y:04d}-{m:02d}-{d:02d}"
    if fmt == 1:
        return f"{m:02d}/{d:02d}/{y}"
    if fmt == 2:
        return f"{MONTHS[m - 1]} {d}, {y}"
    if fmt == 3:
        return f"{d} {MONTHS[m - 1]} {y}"
    return f"{MONTHS[m - 1][:3]} {d} {y}"


def r_money(r, lo=1, hi=20000):
    v = r.randint(lo * 100, hi * 100)
    whole, cents = divmod(v, 100)
    body = f"{whole:,}" if r.random() < 0.6 else str(whole)
    if r.random() < 0.8:
        body += f".{cents:02d}"
    return r.choice(["$", "", "USD ", "€", ""]) + body


def r_int(r, lo, hi):
    return str(r.randint(lo, hi))


def r_code(r, prefix):
    return f"{prefix}-{r.randint(1000, 99999)}"


def r_email(r, name):
    user = name.lower().replace(" ", ".").replace("'", "")
    user = user.encode("ascii", "ignore").decode() or "user"
    return f"{user}@{r.choice(['example.com', 'mail.test', 'corp.example'])}"


def r_phone(r):
    return r.choice([f"+1 {r.randint(200, 999)}-{r.randint(200, 999)}-{r.randint(1000, 9999)}",
                     f"({r.randint(200, 999)}) {r.randint(200, 999)} {r.randint(1000, 9999)}",
                     f"+44 20 {r.randint(1000, 9999)} {r.randint(1000, 9999)}"])


# ---------------------------------------------------------------------------
# Field / domain specs
# ---------------------------------------------------------------------------
@dataclass
class Field:
    keys: list[str]                    # schema key synonyms
    kind: str                          # string | number | integer | date | enum | boolean
    labels: list[str]                  # how the text introduces the value
    gen: Callable                      # r -> surface string (or bool for boolean)
    descs: list[str] = field(default_factory=list)
    enum: list[str] | None = None
    true_text: list[str] | None = None   # boolean surfaces
    false_text: list[str] | None = None
    distractors: list[str] = field(default_factory=list)  # same-kind labels for a different value


def _schema_for(f: Field, key_rng) -> dict:
    s: dict = {}
    if f.kind in ("string", "date"):
        s["type"] = "string"
        if f.kind == "date":
            s["format"] = "date"
    elif f.kind in ("number", "integer", "boolean"):
        s["type"] = f.kind
    elif f.kind == "enum":
        s["enum"] = list(f.enum)
    if f.descs and key_rng.random() < 0.8:
        s["description"] = key_rng.choice(f.descs)
    return s


DOMAINS: dict[str, dict] = {
    "invoice": {
        "fields": [
            Field(["vendor", "seller", "supplier_name", "issuer"], "string", ["From", "Vendor", "Billed by", "Supplier"],
                  lambda r: r.choice(COMPANY), ["Company that issued the invoice", "Seller name"]),
            Field(["invoice_number", "invoice_id", "reference"], "string", ["Invoice #", "Invoice No.", "Ref"],
                  lambda r: r_code(r, r.choice(["INV", "A", "2024"])), ["Invoice identifier"]),
            Field(["invoice_date", "issued_on", "date"], "date", ["Date", "Issued", "Invoice date"], r_date,
                  ["Date the invoice was issued"]),
            Field(["due_date", "payment_due"], "date", ["Due", "Due date", "Pay by"], r_date, ["Payment deadline"]),
            Field(["total", "amount_due", "grand_total", "total_amount"], "number", ["Total", "Amount due", "TOTAL", "Balance due"],
                  r_money, ["Total amount payable", "Final amount owed"], distractors=["Subtotal", "Tax", "Discount"]),
            Field(["currency"], "enum", ["Currency"], lambda r: r.choice(["USD", "EUR", "GBP", "JPY"]),
                  ["ISO currency code"], enum=["USD", "EUR", "GBP", "JPY"]),
            Field(["paid", "is_paid", "settled"], "boolean", [], None, ["Whether the invoice has been paid"],
                  true_text=["Status: PAID", "Payment received, thank you.", "Paid in full."],
                  false_text=["Status: UNPAID", "Payment pending.", "This invoice remains open."]),
        ],
        "array": ("line_items", ["line_items", "items", "lines"], {
            "description": Field(["description", "item", "product"], "string", [], lambda r: r.choice(PRODUCT), ["Item description"]),
            "quantity": Field(["quantity", "qty", "units"], "integer", [], lambda r: r_int(r, 1, 40), ["Number of units"]),
            "unit_price": Field(["unit_price", "price", "rate"], "number", [], lambda r: r_money(r, 1, 900), ["Price per unit"]),
        }),
    },
    "contact": {
        "fields": [
            Field(["name", "full_name", "contact_name", "person"], "string", ["Name", "Contact", "From"], r_name,
                  ["Person's full name"]),
            Field(["email", "email_address", "mail"], "string", ["Email", "E-mail", "Mail"], None, ["Email address"]),
            Field(["phone", "phone_number", "tel", "mobile"], "string", ["Phone", "Tel", "Mobile"], r_phone, ["Phone number"]),
            Field(["company", "organization", "employer"], "string", ["Company", "Org", "Works at"],
                  lambda r: r.choice(COMPANY), ["Employer or organization"]),
            Field(["job_title", "title", "role", "position"], "string", ["Title", "Role", "Position"],
                  lambda r: r.choice(TITLES), ["Job title"]),
            Field(["city", "location_city", "town"], "string", ["City", "Based in", "Location"],
                  lambda r: r.choice(CITY), ["City of residence"]),
            Field(["country", "nation"], "string", ["Country"], lambda r: r.choice(COUNTRY), ["Country"]),
        ],
    },
    "event": {
        "fields": [
            Field(["event_name", "name", "title"], "string", ["Event", "Title", "What"], lambda r: r.choice(EVENTS),
                  ["Name of the event"]),
            Field(["start_date", "date", "when"], "date", ["Date", "When", "Starts"], r_date, ["Event date"]),
            Field(["venue", "place", "location"], "string", ["Venue", "Where", "Location"], lambda r: r.choice(VENUES),
                  ["Venue name"]),
            Field(["city", "host_city"], "string", ["City"], lambda r: r.choice(CITY), ["City hosting the event"]),
            Field(["ticket_price", "price", "cost"], "number", ["Tickets", "Price", "Admission"],
                  lambda r: r_money(r, 0, 400), ["Ticket price"], distractors=["Early bird", "Parking"]),
            Field(["capacity", "max_attendees", "seats"], "integer", ["Capacity", "Seats", "Max attendees"],
                  lambda r: r_int(r, 10, 5000), ["Maximum number of attendees"]),
            Field(["is_online", "virtual", "online"], "boolean", [], None, ["Whether the event is online"],
                  true_text=["Format: online", "Streamed live, join from anywhere."],
                  false_text=["Format: in person", "In-person only, no stream."]),
            Field(["category", "type", "kind"], "enum", ["Type", "Category"],
                  lambda r: r.choice(["conference", "concert", "workshop", "meetup"]), ["Event category"],
                  enum=["conference", "concert", "workshop", "meetup"]),
        ],
    },
    "shipment": {
        "fields": [
            Field(["tracking_number", "tracking_id", "awb"], "string", ["Tracking", "Tracking #", "AWB"],
                  lambda r: r_code(r, r.choice(["1Z", "TRK", "JD"])), ["Carrier tracking number"]),
            Field(["carrier", "shipper"], "enum", ["Carrier", "Via"], lambda r: r.choice(["UPS", "FedEx", "DHL", "USPS"]),
                  ["Shipping company"], enum=["UPS", "FedEx", "DHL", "USPS"]),
            Field(["origin_city", "from_city", "origin"], "string", ["From", "Origin", "Ships from"],
                  lambda r: r.choice(CITY), ["City the parcel ships from"]),
            Field(["destination_city", "to_city", "destination"], "string", ["To", "Destination", "Deliver to"],
                  lambda r: r.choice(CITY), ["Delivery city"]),
            Field(["ship_date", "shipped_on", "dispatch_date"], "date", ["Shipped", "Dispatch date", "Ship date"], r_date,
                  ["Date shipped"]),
            Field(["weight_kg", "weight", "gross_weight"], "number", ["Weight", "Gross weight"],
                  lambda r: f"{r.randint(1, 900)}.{r.randint(0, 9)} kg", ["Weight in kilograms"],
                  distractors=["Volumetric weight"]),
            Field(["packages", "parcel_count", "pieces"], "integer", ["Packages", "Pieces", "Parcels"],
                  lambda r: r_int(r, 1, 30), ["Number of packages"]),
            Field(["signature_required", "needs_signature"], "boolean", [], None, ["Whether a signature is required"],
                  true_text=["Signature required on delivery.", "SIGNATURE: YES"],
                  false_text=["No signature needed.", "SIGNATURE: NO"]),
        ],
    },
    # Held out: never seen in training.
    "job": {
        "fields": [
            Field(["job_title", "position", "role"], "string", ["Position", "Role", "We are hiring a"],
                  lambda r: r.choice(TITLES), ["Title of the open position"]),
            Field(["company", "employer", "hiring_company"], "string", ["Company", "Employer"],
                  lambda r: r.choice(COMPANY), ["Hiring company"]),
            Field(["location", "city", "office"], "string", ["Location", "Office", "Based in"],
                  lambda r: r.choice(CITY), ["Job location"]),
            Field(["salary_min", "min_salary", "pay_from"], "number", ["Salary from", "Pay from", "Minimum salary"],
                  lambda r: r_money(r, 30000, 90000), ["Lower bound of the salary range"], distractors=["Signing bonus"]),
            Field(["posted_date", "posted_on", "date_posted"], "date", ["Posted", "Date posted"], r_date,
                  ["Date the job was posted"]),
            Field(["remote", "is_remote", "remote_ok"], "boolean", [], None, ["Whether the role is remote"],
                  true_text=["Fully remote.", "Remote: yes"], false_text=["On-site only.", "Remote: no"]),
            Field(["employment_type", "contract_type"], "enum", ["Type", "Employment"],
                  lambda r: r.choice(["full-time", "part-time", "contract"]), ["Employment type"],
                  enum=["full-time", "part-time", "contract"]),
            Field(["years_experience", "experience_years", "min_experience"], "integer", ["Experience", "Years of experience"],
                  lambda r: r_int(r, 0, 15), ["Minimum years of experience"]),
        ],
    },
}

NOISE = ["Thank you for your business.", "Please keep this for your records.", "Questions? Reply to this email.",
         "Page 1 of 1", "Ref code 7731-B attached.", "Call us Monday to Friday.", "Confidential.",
         "See terms on the back.", "Printed 08:14.", "--"]


class Builder:
    """Builds text while recording exact byte spans of inserted values."""

    def __init__(self):
        self.parts: list[str] = []
        self.n = 0

    def lit(self, s: str):
        self.parts.append(s)
        self.n += len(s.encode("utf-8"))

    def val(self, s: str) -> list[int]:
        start = self.n
        self.lit(s)
        return [start, self.n]

    def text(self) -> str:
        return "".join(self.parts)


def _sep(r, style):
    return {"form": "\n", "prose": " ", "compact": " | "}[style]


def make_example(r: random.Random, domain: str) -> dict:
    spec = DOMAINS[domain]
    style = r.choice(["form", "form", "prose", "compact"])
    b = Builder()
    labels: dict = {}
    props: dict = {}

    fields = list(spec["fields"])
    r.shuffle(fields)
    # Choose which fields appear in the schema (most) and in the text (most of those).
    segments: list[tuple[Field, str]] = []
    for f in fields:
        in_schema = r.random() < 0.85
        in_text = r.random() < 0.75
        key = r.choice(f.keys)
        if key in props:
            key = f.keys[0] if f.keys[0] not in props else key + "_2"
        if in_schema:
            props[key] = _schema_for(f, r)
            labels[key] = None
        if in_text:
            segments.append((f, key if in_schema else None))

    if domain == "contact":
        name = r_name(r)

    def emit(f: Field, key: str | None, first: bool):
        if f.kind == "boolean":
            v = r.random() < 0.5
            b.lit(r.choice(f.true_text if v else f.false_text))
            if key:
                labels[key] = {"choice": v}
            return
        if f.gen is None:  # email
            surface = r_email(r, name if domain == "contact" else r_name(r))
        else:
            surface = f.gen(r)
        # Same-kind distractor before the real value (must not be extracted).
        if f.distractors and r.random() < 0.4:
            dl = r.choice(f.distractors)
            b.lit(f"{dl}: {f.gen(r)}{_sep(r, style)}")
        lab = r.choice(f.labels) if f.labels else ""
        if style == "prose" and r.random() < 0.5:
            b.lit(f"{lab.lower()} is " if lab else "")
        else:
            b.lit(f"{lab}: " if lab else "")
        span = b.val(surface)
        if style == "prose":
            b.lit(".")
        if key:
            labels[key] = {"choice": surface} if f.kind == "enum" else {"span": span}

    if style == "prose" and domain in ("contact", "job"):
        b.lit(r.choice(["Hi team, ", "Hello, ", "FYI: ", ""]))
    for i, (f, key) in enumerate(segments):
        if i:
            b.lit(_sep(r, style))
        if r.random() < 0.15:
            b.lit(r.choice(NOISE) + _sep(r, style))
        emit(f, key, i == 0)

    # Arrays (invoice line items), in document order.
    if "array" in spec and r.random() < 0.8:
        _, akeys, sub = spec["array"]
        akey = r.choice(akeys)
        in_schema = r.random() < 0.9
        n_items = r.randint(0, 4)
        subkeys = {name: r.choice(f.keys) for name, f in sub.items()}
        if in_schema:
            props[akey] = {"type": "array", "maxItems": 4, "items": {"type": "object", "properties": {
                subkeys[name]: _schema_for(f, r) for name, f in sub.items()}}}
            for i in range(4):
                for name in sub:
                    labels[f"{akey}[{i}].{subkeys[name]}"] = None
        if n_items:
            b.lit(_sep(r, style) + r.choice(["Items:", "Details:", "Lines:"]) + "\n")
        for i in range(n_items):
            q, desc, price = sub["quantity"].gen(r), sub["description"].gen(r), sub["unit_price"].gen(r)
            layout = r.randrange(3)
            if layout == 0:
                sq = b.val(q); b.lit(" x "); sd = b.val(desc); b.lit(" @ "); sp = b.val(price)
            elif layout == 1:
                sd = b.val(desc); b.lit(", qty "); sq = b.val(q); b.lit(", "); sp = b.val(price); b.lit(" each")
            else:
                b.lit("- "); sd = b.val(desc); b.lit(" ("); sq = b.val(q); b.lit(" units) "); sp = b.val(price)
            b.lit("\n")
            if in_schema:
                labels[f"{akey}[{i}].{subkeys['description']}"] = {"span": sd}
                labels[f"{akey}[{i}].{subkeys['quantity']}"] = {"span": sq}
                labels[f"{akey}[{i}].{subkeys['unit_price']}"] = {"span": sp}

    if r.random() < 0.3:
        b.lit(_sep(r, style) + r.choice(NOISE))
    if not props:
        f = spec["fields"][0]
        props[f.keys[0]] = _schema_for(f, r)
        labels[f.keys[0]] = None
    schema = {"type": "object", "properties": props}
    return {"text": b.text(), "schema": schema, "labels": labels, "domain": domain}


def sampler(seed: int, domains: list[str]):
    r = random.Random(seed)
    return lambda: make_example(r, r.choice(domains))


def dataset(n: int, seed: int, domains: list[str]) -> list[dict]:
    """`domains` may include "random" (invented schemas). The random-call order
    matches `sampler`, so fixed-domain test sets are unchanged."""
    r = random.Random(seed)
    return [make_random_example(r) if d == "random" else make_example(r, d)
            for d in (r.choice(domains) for _ in range(n))]


# ---------------------------------------------------------------------------
# Random-schema domains: an endless supply of invented schemas, so the model
# must learn the general skill of matching a schema's words to the labels in
# the text, rather than memorizing a few domains' keys.
#
# Every content word used by the held-out `job` domain is excluded from this
# vocabulary, so transfer to `job` cannot come from memorized words.
# ---------------------------------------------------------------------------
JOB_WORDS = {
    "based", "bound", "city", "company", "contract", "date", "employer", "employment", "experience", "full",
    "fully", "hiring", "job", "location", "lower", "min", "minimum", "office", "ok", "only", "open", "part",
    "pay", "position", "posted", "range", "remote", "role", "salary", "site", "time", "title", "type", "years",
}
_VOCAB_RAW = """
account active address agent alarm album amount animal answer apple area arrival asset author badge balance
band bank base basket batch battery berth bill block board boat bonus book border bottle box branch brand
bridge budget building bus cabin cable camera campus card cargo case cash category cell center chair channel
chapter charge check chef chip claim class client clinic cloud club coach code coffee color comment contact
copy corner count country coupon course court cover credit crew cup customer cycle deadline deck delivery
deposit depot design desk device diet discount distance dock doctor door dose draft driver duration edition
energy engine entry equipment estimate event exit expense factory fee field file fleet flight floor folder
fuel fund game garage gate grade grant guest guide hall height hotel hour house income index insurance item
journey key kitchen label lake lane language layer lease lens level library license light limit line link
list load loan lock lot machine manager market match meal meeting member menu meter model module month motor
name network note number order owner package page panel parcel park partner pass patient payment period
permit phone photo pick plan plant plate platform player plot point policy pool port post power premium price
print priority process product profile project property quantity quota rack rate ratio reader reason receipt
record region release rent repair report request reserve resource result review reward room route row rule
sample scale schedule school score screen season seat sector seller sensor serial server service session
share shelf shift ship shop signal size skill slot software source space speed sponsor staff stage station
status step stock storage store street student studio style subject supplier supply table tank target task
tax team term test theme ticket tier tire token tool topic total tour tower track trade trailer train
transfer trip truck unit upgrade usage user value vehicle vendor venue version vessel visit volume voucher
wallet warehouse warranty water weight width window yard zone
initial final current primary secondary net gross daily monthly annual expected actual estimated
"""
VOCAB = sorted(w for w in set(_VOCAB_RAW.split()) if w not in JOB_WORDS)
_KINDS = ["string"] * 4 + ["number"] * 3 + ["integer"] * 2 + ["date"] * 2 + ["enum"] * 2 + ["boolean"] * 2
_BOOL_WORDS = [("yes", "no"), ("true", "false"), ("Y", "N"), ("YES", "NO")]


def _field_words(r) -> list[str]:
    return [r.choice(VOCAB) for _ in range(r.choice([1, 1, 2, 2, 3]))]


def _render_label(r, words: list[str]) -> str:
    style = r.randrange(5)
    if style == 0:
        return " ".join(words).title()
    if style == 1:
        return " ".join(words).upper()
    if style == 2:
        return " ".join(words)
    if style == 3:
        return " ".join([words[0].title()] + words[1:])
    return "-".join(words).title()


def _render_key(r, words: list[str]) -> str:
    if r.random() < 0.3:
        return words[0] + "".join(w.title() for w in words[1:])  # camelCase
    return "_".join(words)


def _random_value(r, kind: str) -> str:
    if kind == "string":
        pick = r.randrange(5)
        if pick == 0:
            return r.choice(VOCAB).title() + " " + r.choice(VOCAB).title()
        if pick == 1:
            return r_code(r, r.choice(VOCAB)[:3].upper())
        if pick == 2:
            return r_name(r)
        if pick == 3:
            return r.choice(COMPANY)
        return r.choice(CITY)
    if kind == "number":
        pick = r.randrange(3)
        if pick == 0:
            return r_money(r, 0, 50000)
        if pick == 1:
            return f"{r.randint(0, 999)}.{r.randint(0, 99):02d}"
        return f"{r.randint(1, 900)}.{r.randint(0, 9)} {r.choice(['kg', 'km', 'm', 'L', '%'])}"
    if kind == "integer":
        return str(r.randint(0, 99999) if r.random() < 0.3 else r.randint(0, 120))
    return r_date(r)


def make_random_example(r: random.Random) -> dict:
    """One document over a freshly invented schema."""
    style = r.choice(["form", "form", "prose", "compact"])
    sep = _sep(r, style)
    b = Builder()
    props: dict = {}
    labels: dict = {}
    for _ in range(r.randint(3, 9)):
        words = _field_words(r)
        key = _render_key(r, words)
        if key in props:
            continue
        kind = r.choice(_KINDS)
        in_schema = r.random() < 0.85
        in_text = r.random() < 0.75
        schema: dict = {}
        if kind in ("string", "date"):
            schema["type"] = "string"
            if kind == "date":
                schema["format"] = "date"
        elif kind == "enum":
            options = sorted({r.choice(VOCAB) for _ in range(r.randint(2, 5))})
            if len(options) < 2:
                options.append(options[0] + "s")
            schema["enum"] = options
        else:
            schema["type"] = kind
        if r.random() < 0.6:
            schema["description"] = r.choice(["The ", "", "Recorded "]) + " ".join(words) + r.choice(["", " value", " of the record"])
        if in_schema:
            props[key] = schema
            labels[key] = None
        if not in_text:
            continue
        if b.n:
            b.lit(sep)
        if r.random() < 0.12:
            b.lit(r.choice(NOISE) + sep)
        label = _render_label(r, words)
        if kind == "boolean":
            v = r.random() < 0.5
            b.lit(f"{label}: {r.choice(_BOOL_WORDS)[0 if v else 1]}")
            if in_schema:
                labels[key] = {"choice": v}
            continue
        if kind == "enum":
            opt = r.choice(schema["enum"])
            b.lit(f"{label}: {r.choice([opt, opt.upper(), opt.title()]) if r.random() < 0.3 else opt}")
            if in_schema:
                labels[key] = {"choice": opt}
            continue
        if r.random() < 0.3:  # same-kind distractor under a different label
            b.lit(f"{_render_label(r, _field_words(r))}: {_random_value(r, kind)}{sep}")
        b.lit(f"{label} is " if style == "prose" and r.random() < 0.5 else f"{label}: ")
        span = b.val(_random_value(r, kind))
        if style == "prose":
            b.lit(".")
        if in_schema:
            labels[key] = {"span": span}
    if not props:
        props["note"] = {"type": "string"}
        labels["note"] = None
    return {"text": b.text(), "schema": {"type": "object", "properties": props}, "labels": labels, "domain": "random"}


def mixed_sampler(seed: int, domains: list[str], random_frac: float):
    """Fixed-domain documents, plus invented-schema documents with probability `random_frac`."""
    r = random.Random(seed)
    return lambda: make_random_example(r) if r.random() < random_frac else make_example(r, r.choice(domains))
