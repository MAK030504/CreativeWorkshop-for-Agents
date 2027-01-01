"""Read a CSV the way people write them: any separator, 1,234.5 or 1.234,5, currency signs, percent signs and gaps."""
import codecs
import csv
import datetime
import io
import math
import re

SIGNS = "$€£¥₹₩₽₺₨"
EMPTY = {"", "-", "–", "—", "n/a", "na", "nan", "null", "none", "#n/a"}
NUMBER = re.compile(rf"^(?P<open>\()?(?P<minus>[-+−])?\s*(?P<before>[{SIGNS}])?\s*(?P<minus2>[-−])?(?P<digits>\d[\d.,'\s\u00a0\u202f]*|[.,]\d+)"
                    rf"(?P<power>[eE][-+]?\d+)?\s*(?P<after>[%{SIGNS}])?(?P<close>\))?$")
DATES = ("%Y-%m-%d", "%Y/%m/%d", "%Y.%m.%d", "%Y-%m", "%b %Y", "%B %Y", "%b %d, %Y", "%B %d, %Y", "%b %d %Y", "%B %d %Y",
         "%d %b %Y", "%d %B %Y", "%d-%b-%Y", "%d-%b-%y", "%b-%Y", "%m/%Y")
WEEKDAY = re.compile(r"^(mon|tues?|wed(nes)?|thu(rs)?|fri|sat(ur)?|sun)(day)?\.?,?\s+", re.I)
TIME = re.compile(r"(?<=\d)(?:[T\s]|,\s)\s*(?P<hour>\d{1,2}):(?P<minute>\d{2})(:(?P<second>\d{2})([.,]\d+)?)?\s*(?P<half>[ap]\.?m\.?)?"
                  r"\s*(?P<zone>Z|UTC|GMT|[+-]\d{2}:?\d{2})?$", re.I)
SHORT = re.compile(r"^(\d{1,2})([/.-])(\d{1,2})\2(\d{4}|\d{2})$")       # 3/4/2026, which is in March or in April


class Stop(Exception):
    """The table is fine but cannot be drawn like this; says why and what to do instead."""

    def __init__(self, code, message, fix):
        super().__init__(message)
        self.code, self.fix = code, fix


def _text(path):
    with open(path, "rb") as f:
        data = f.read()
    if data.startswith((b"PK\x03\x04", b"PK\x05\x06", b"PK\x07\x08")):
        raise Stop("table.not-csv", "this is an office file and not a CSV", "save the sheet as CSV first, or use document.convert.office-format")
    if data.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        return data.decode("utf-16")
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise Stop("table.encoding", "the table is not in UTF-8", "save it as CSV UTF-8 and try again") from None


def _rows(text):
    """(rows, separator). The right separator cuts the rows into the most cells of the same number."""
    best = None
    for separator in ",;\t|":
        rows = [[cell.strip() for cell in row] for row in csv.reader(io.StringIO(text), delimiter=separator)]
        rows = [row for row in rows if any(row)]
        if not rows:
            continue
        widths = [len(row) for row in rows]
        usual = max(set(widths), key=widths.count)
        score = (usual > 1, widths.count(usual) / len(rows), usual)
        if best is None or score > best[0]:
            best = score, rows, separator
    if best is None or len(best[1]) < 1 or not best[0][0]:
        raise Stop("table.one-column", "the table needs a column with names and at least one column with numbers",
                   "use a CSV such as: month,visitors")
    rows = best[1]
    width = max(len(row) for row in rows)
    return [row + [""] * (width - len(row)) for row in rows], best[2]


def _digits(digits, comma):
    """The digits with a dot for the decimals, or None when they cannot be meant with this decimal mark: 1.20 is not a hundred and twenty."""
    mark, group = (",", r"\.") if comma else (r"\.", ",")
    space = r"'\s\u00a0\u202f"
    if not re.fullmatch(rf"(\d+|[1-9]\d{{0,2}}([{group}{space}]\d{{2,3}})*[{group}{space}]\d{{3}})?({mark}\d*)?", digits.strip()):
        return None
    return re.sub(rf"[{group}{space}]", "", digits).replace(",", ".")


def _marked(cells):
    """(a number that can only have a decimal point, one that can only have a decimal comma), None for what there is not."""
    found = [None, None]
    for cell in cells:
        match = NUMBER.match(cell)
        if match:
            ways = [_digits(match["digits"], comma) is not None for comma in (False, True)]
            if ways[0] != ways[1]:
                found[ways[1]] = found[ways[1]] or cell
    return found


def decimal_comma(cells, others, separator, name=""):
    """(whether 1,5 means one and a half in this column, a number that could be read both ways or None).

    The column itself decides. If its numbers could be both, such as 1,234, the rest of the table does, and then the
    separator: a semicolon is usual where the comma is taken for decimals.
    """
    dot, comma = _marked(cells)
    if dot and comma:
        raise Stop("table.mixed-numbers", f"the column {name!r} has {dot!r} with a decimal point and {comma!r} with a decimal comma",
                   "write all numbers of the column in the same way")
    if dot or comma:
        return bool(comma), None
    dot, comma = _marked(others)
    if bool(dot) != bool(comma):
        return bool(comma), None
    unsure = next((cell for cell in cells if re.search(r"\d[.,]\d", cell) and NUMBER.match(cell)), None)
    return separator == ";", unsure if separator == ";" else None


def number(cell, comma=False):
    """The number in a cell, None for an empty one, or ValueError."""
    if cell.lower() in EMPTY:
        return None
    match = NUMBER.match(cell)
    if not match or bool(match["open"]) != bool(match["close"]):
        raise ValueError(cell)
    digits = _digits(match["digits"], comma)
    if digits is None:
        raise ValueError(cell)
    value = float(digits + (match["power"] or ""))
    if not math.isfinite(value):
        raise ValueError(cell)
    return -value if match["open"] or match["minus"] in ("-", "−") or match["minus2"] else value


def _date(cell, day_first=None):
    """The date in a cell, with its time when it has one, or ValueError. day_first says what 3/4/2026 means."""
    cell, after = WEEKDAY.sub("", cell), datetime.timedelta()
    time = TIME.search(cell)
    if time:
        cell, hour, half = cell[:time.start()], int(time["hour"]), (time["half"] or "").lower()[:1]
        if hour > 23 or half and not 1 <= hour <= 12 or int(time["minute"]) > 59:
            raise ValueError(cell)
        hour = hour % 12 + 12 * (half == "p") if half else hour
        after = datetime.timedelta(hours=hour, minutes=int(time["minute"]), seconds=int(time["second"] or 0))
    short = SHORT.match(cell)
    if short:
        one, mark, two, year = short.groups()
        if day_first is None or mark == "." and len(year) == 2 and len(one + two) < 4:      # 1.2.10 is more likely a version
            raise ValueError(cell)
        day, month = (one, two) if day_first else (two, one)
        return datetime.datetime.strptime(f"{day} {month} {year}", "%d %m %Y" if len(year) == 4 else "%d %m %y") + after
    for form in DATES:
        try:
            return datetime.datetime.strptime(cell, form) + after
        except ValueError:
            pass
    raise ValueError(cell)


def _in_order(values):
    """Whether the values only go up, or only down."""
    pairs = list(zip(values, values[1:]))
    return all(a < b for a, b in pairs) or all(a > b for a, b in pairs)


def dates(cells, separator):
    """(the dates, or None when one of the cells is no date; a date that could be read both ways, or None).

    The whole column decides between 3/4/2026 in March and in April: a 13 can only be a day. If that does not help, the reading
    that puts the rows in order does, then the mark between the numbers, and then the separator, as for the decimal comma.
    """
    if len(cells) > 1 and all(re.fullmatch(r"(19|20)\d{6}", cell) for cell in cells):         # 20260304, as web statistics write it
        return _all(lambda cell: datetime.datetime.strptime(cell, "%Y%m%d"), cells), None
    found = {day_first: _all(lambda cell: _date(cell, day_first), cells) for day_first in (False, True)}
    found = {day_first: values for day_first, values in found.items() if values}
    if not found:
        return None, None
    if len(found) == 1 or found[False] == found[True]:
        return next(iter(found.values())), None
    ordered = [day_first for day_first, values in found.items() if _in_order(values)]
    if len(ordered) == 1 and len(cells) > 2:
        return found[ordered[0]], None
    at = next(i for i, (one, two) in enumerate(zip(found[False], found[True])) if one != two)
    if "." in WEEKDAY.sub("", cells[at])[:3]:
        return found[True], None
    return found[separator == ";"], at


def _all(convert, cells):
    """The converted cells, or None when one of them is something else."""
    try:
        return [convert(cell) for cell in cells]
    except ValueError:
        return None


class Table:
    """names: the first column. axis: the same as dates or numbers, or None. series: {heading: numbers}."""

    def __init__(self, path, columns=""):
        rows, separator = _rows(_text(path))
        others = [cell for row in rows for cell in row[1:]]
        usual, _ = decimal_comma([], others, separator)
        self.unsure = {}                        # numbers that could be read in two ways, and how they were read

        def convert(cell):
            return number(cell, usual)

        first = _all(lambda cell: number(cell, decimal_comma([cell], others, separator)[0]), rows[0][1:])
        for cell in rows[0][1:] if first is None else []:
            match = NUMBER.match(cell)
            if match and _digits(match["digits"], False) is None and _digits(match["digits"], True) is None and not re.fullmatch(r"\d+\.\d+\.\d+", cell):
                raise Stop("table.not-numbers", f"{cell!r} in the first row is not a number", "correct the cell")
        years = first and all(v is not None and v == int(v) and 1900 <= v <= 2100 for v in first)
        headed = not first or not any(rows[0][1:]) or not rows[0][0] or years and len(rows[0]) > 2
        head, body = (rows[0], rows[1:]) if headed else ([""] * len(rows[0]), rows)
        if not body:
            raise Stop("table.empty", "the table has headings and no rows", "add at least one row with numbers")
        self.heading, self.names = head[0], [row[0] for row in body]
        self.axis, at = dates(self.names, separator) if all(self.names) else (None, None)
        self.unsure_date = None if at is None else (self.names[at], self.axis[at])
        self.dates = self.axis is not None
        if not self.dates:
            values = _all(convert, self.names)
            self.axis = values if values and None not in values else None

        wanted = [name.strip().casefold() for name in columns.split(",") if name.strip()]
        self.series, self.skipped, units = {}, [], set()
        for at in range(1, len(head)):
            cells = [row[at] for row in body]
            name = head[at] or (f"Column {at + 1}" if len(head) > 2 else "")
            if wanted and name.casefold() not in wanted or not any(cells):
                continue
            values = None
            if all(NUMBER.match(cell) or cell.lower() in EMPTY for cell in cells):
                comma, unsure = decimal_comma(cells, others, separator, name)
                values = _all(lambda cell: number(cell, comma), cells)
                if unsure and values:
                    self.unsure[unsure] = number(unsure, comma)
            if values is None or all(value is None for value in values):
                if wanted:
                    wrong = next((c for c in cells if _all(convert, [c]) is None), "")
                    raise Stop("table.not-numbers", f"column {name} holds {wrong!r}, which is not a number", "correct the cell or choose other columns")
                self.skipped.append(name)
                continue
            while name in self.series:
                name += " "
            self.series[name] = values
            for match in map(NUMBER.match, cells):
                if match:
                    units.add(match["before"] or match["after"] or "")
        missing = [name for name in wanted if name not in {n.strip().casefold() for n in self.series}]
        if missing:
            raise Stop("setting.invalid", f"there is no column {missing[0]!r}", "columns in this table: " + ", ".join(filter(None, head[1:])))
        if not self.series:
            cell = next((c for row in body for c in row[1:] if c and _all(convert, [c]) is None), "")
            raise Stop("table.no-numbers", f"no column holds only numbers; {cell!r} is not one", "remove words from the number columns")
        self.unit = units.pop() if len(units) == 1 else ""
