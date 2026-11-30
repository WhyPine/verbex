//! Deterministic value normalization (DESIGN.md §6). The model only points at
//! spans; these functions turn span text into typed values. They never use
//! floating point, so numbers are reproduced exactly as written.

/// Parses a number span into an exact canonical decimal string
/// (`-?(0|[1-9][0-9]*)(\.[0-9]*[1-9])?`). Returns `None` if the span is not
/// unambiguously a number.
///
/// Separator rules when `decimal` is not given:
/// * both `,` and `.` present: the last one is the decimal separator;
/// * only `,`: thousands separator if it occurs more than once or is followed by
///   exactly 3 digits, otherwise decimal;
/// * only `.`: thousands separator if it occurs more than once, otherwise decimal.
pub fn parse_number(raw: &str, decimal: Option<char>, integer: bool) -> Option<String> {
    let mut s = raw.trim();
    let mut negative = false;
    if s.starts_with('(') && s.ends_with(')') && s.len() >= 2 {
        negative = true;
        s = s[1..s.len() - 1].trim();
    }
    // Strip non-numeric prefix/suffix (currency symbols, units, %), keeping signs.
    let is_core = |c: char| c.is_ascii_digit() || c == '-' || c == '\u{2212}' || c == '+';
    let start = s.find(is_core)?;
    let end = s.rfind(|c: char| c.is_ascii_digit())? + 1;
    if end <= start {
        return None;
    }
    // Only a short unit/currency marker may surround the number ("$", "EUR",
    // "kg", "%"); a span with real text around a number is not a number.
    let affix_ok = |a: &str| {
        let a = a.trim();
        a.chars().count() <= 4 && !a.contains(char::is_whitespace)
    };
    if !affix_ok(&s[..start]) || !affix_ok(&s[end..]) {
        return None;
    }
    let mut core = &s[start..end];
    match core.chars().next() {
        Some('-') | Some('\u{2212}') => {
            negative = !negative;
            core = core.trim_start_matches(['-', '\u{2212}']).trim_start();
        }
        Some('+') => core = core[1..].trim_start(),
        _ => {}
    }
    // Remaining characters may only be digits, separators and grouping spaces.
    let mut cleaned = String::with_capacity(core.len());
    for c in core.chars() {
        match c {
            '0'..='9' | ',' | '.' => cleaned.push(c),
            ' ' | '\u{a0}' | '\u{202f}' | '\'' | '\u{2019}' => {} // grouping
            _ => return None,
        }
    }
    if cleaned.is_empty() || !cleaned.starts_with(|c: char| c.is_ascii_digit()) {
        return None;
    }

    let commas = cleaned.matches(',').count();
    let dots = cleaned.matches('.').count();
    let dec: Option<char> = match decimal {
        Some(d) => Some(d),
        None => match (commas, dots) {
            (0, 0) => None,
            (_, 0) => {
                let tail = cleaned.rsplit(',').next().unwrap_or("");
                if commas > 1 || tail.len() == 3 { None } else { Some(',') }
            }
            (0, _) => if dots > 1 { None } else { Some('.') },
            _ => {
                if cleaned.rfind(',') > cleaned.rfind('.') { Some(',') } else { Some('.') }
            }
        },
    };

    let (int_part, frac_part) = match dec {
        Some(d) => {
            if cleaned.matches(d).count() > 1 {
                return None;
            }
            match cleaned.split_once(d) {
                Some((a, b)) => (a.to_string(), b.to_string()),
                None => (cleaned.clone(), String::new()),
            }
        }
        None => (cleaned.clone(), String::new()),
    };
    if frac_part.contains([',', '.']) {
        return None;
    }
    // Validate thousands grouping in the integer part.
    let groups: Vec<&str> = int_part.split([',', '.']).collect();
    if groups.len() > 1 {
        if groups[0].is_empty() || groups[0].len() > 3 || groups[1..].iter().any(|g| g.len() != 3) {
            return None;
        }
    }
    let digits: String = groups.concat();
    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let int_norm = digits.trim_start_matches('0');
    let int_norm = if int_norm.is_empty() { "0" } else { int_norm };
    let frac_norm = frac_part.trim_end_matches('0');
    if integer && !frac_norm.is_empty() {
        return None;
    }
    let mut out = String::new();
    let is_zero = int_norm == "0" && frac_norm.is_empty();
    if negative && !is_zero {
        out.push('-');
    }
    out.push_str(int_norm);
    if !frac_norm.is_empty() {
        out.push('.');
        out.push_str(frac_norm);
    }
    Some(out)
}

const MONTHS: [&str; 12] = [
    "january", "february", "march", "april", "may", "june", "july", "august",
    "september", "october", "november", "december",
];
const WEEKDAYS: [&str; 7] = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"];

fn month_from_name(t: &str) -> Option<u32> {
    if t.len() < 3 {
        return None;
    }
    let t = t.strip_suffix('.').unwrap_or(t);
    MONTHS
        .iter()
        .position(|m| *m == t || (t.len() >= 3 && m.starts_with(t) && (t.len() == 3 || t == "sept")))
        .map(|i| i as u32 + 1)
}

fn days_in_month(y: u32, m: u32) -> u32 {
    match m {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 if (y % 4 == 0 && y % 100 != 0) || y % 400 == 0 => 29,
        2 => 28,
        _ => 0,
    }
}

fn ymd(y: u32, m: u32, d: u32) -> Option<String> {
    if !(1000..=9999).contains(&y) || !(1..=12).contains(&m) || d == 0 || d > days_in_month(y, m) {
        return None;
    }
    Some(format!("{y:04}-{m:02}-{d:02}"))
}

/// Parses a date span into ISO 8601 `YYYY-MM-DD`. Two-digit years are rejected
/// (ambiguous). Numeric `A/B/YYYY` is month-first unless `dayfirst`.
pub fn parse_date(raw: &str, dayfirst: bool) -> Option<String> {
    let lower = raw.trim().to_lowercase();
    let tokens: Vec<String> = lower
        .split(|c: char| !c.is_alphanumeric())
        .filter(|t| !t.is_empty())
        .filter(|t| !WEEKDAYS.iter().any(|w| w.starts_with(*t) && t.len() >= 3))
        .map(|t| {
            // Strip ordinal suffixes: 1st, 2nd, 3rd, 12th.
            for suf in ["st", "nd", "rd", "th"] {
                if let Some(n) = t.strip_suffix(suf) {
                    if !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit()) {
                        return n.to_string();
                    }
                }
            }
            t.to_string()
        })
        .collect();
    if tokens.len() != 3 {
        return None;
    }
    let num = |t: &str| -> Option<u32> {
        if t.bytes().all(|b| b.is_ascii_digit()) && t.len() <= 4 { t.parse().ok() } else { None }
    };
    let (a, b, c) = (&tokens[0], &tokens[1], &tokens[2]);

    // YYYY-MM-DD
    if a.len() == 4 && a.bytes().all(|x| x.is_ascii_digit()) {
        return ymd(num(a)?, num(b)?, num(c)?);
    }
    if c.len() != 4 {
        return None;
    }
    let year = num(c)?;
    match (month_from_name(a), month_from_name(b)) {
        (Some(m), None) => ymd(year, m, num(b)?), // March 12 2024
        (None, Some(m)) => ymd(year, m, num(a)?), // 12 March 2024
        (None, None) => {
            let (x, y) = (num(a)?, num(b)?);
            if dayfirst { ymd(year, y, x) } else { ymd(year, x, y) }
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numbers() {
        assert_eq!(parse_number("$1,234.50", None, false).as_deref(), Some("1234.5"));
        assert_eq!(parse_number("1.234,50 €", None, false).as_deref(), Some("1234.5"));
        assert_eq!(parse_number("1,234", None, false).as_deref(), Some("1234"));
        assert_eq!(parse_number("1,5", None, false).as_deref(), Some("1.5"));
        assert_eq!(parse_number("(42.00)", None, true).as_deref(), Some("-42"));
        assert_eq!(parse_number("-0.0", None, false).as_deref(), Some("0"));
        assert_eq!(parse_number("12 500", None, true).as_deref(), Some("12500"));
        assert_eq!(parse_number("0042", None, true).as_deref(), Some("42"));
        assert_eq!(parse_number("1.234", Some(','), false).as_deref(), Some("1234"));
        assert_eq!(parse_number("12.5", None, true), None);
        assert_eq!(parse_number("12a34", None, false), None);
        assert_eq!(parse_number("1,23,4", None, false), None);
        assert_eq!(parse_number("abc", None, false), None);
        assert_eq!(parse_number("USD 12", None, true).as_deref(), Some("12"));
        assert_eq!(parse_number("75 kg", None, true).as_deref(), Some("75"));
        assert_eq!(parse_number("She's 34 and lives", None, true), None);
        assert_eq!(parse_number("joined us. 34", None, true), None);
    }

    #[test]
    fn dates() {
        assert_eq!(parse_date("2024-03-12", false).as_deref(), Some("2024-03-12"));
        assert_eq!(parse_date("03/12/2024", false).as_deref(), Some("2024-03-12"));
        assert_eq!(parse_date("12/03/2024", true).as_deref(), Some("2024-03-12"));
        assert_eq!(parse_date("12th March, 2024", false).as_deref(), Some("2024-03-12"));
        assert_eq!(parse_date("Tuesday, Mar 12 2024", false).as_deref(), Some("2024-03-12"));
        assert_eq!(parse_date("Sept 1, 2024", false).as_deref(), Some("2024-09-01"));
        assert_eq!(parse_date("2023-02-29", false), None);
        assert_eq!(parse_date("03/12/24", false), None);
        assert_eq!(parse_date("next tuesday", false), None);
    }
}
