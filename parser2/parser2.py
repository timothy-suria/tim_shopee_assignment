import sys
import csv
import json
from collections import Counter, defaultdict, deque
from datetime import datetime
from urllib.parse import urlparse
import hashlib
import random


def clean_website(url):
    if not url:
        return ''
    p = urlparse(url if '://' in url else '//' + url)
    host = p.netloc or p.path
    if host.startswith('www.'):
        host = host[4:]
    return host.lower()


def domain_from_email(email):
    if not email:
        return ''
    parts = email.split('@')
    return parts[-1].lower() if len(parts) > 1 else ''


def parse_date(s):
    if not s:
        return None
    s = s.strip()
    for fmt in ('%Y-%m-%d', '%Y/%m/%d', '%d-%m-%Y'):
        try:
            return datetime.strptime(s, fmt).date()
        except Exception:
            continue
    try:
        return datetime.fromisoformat(s).date()
    except Exception:
        return None


class FMEstimator:
    """
    Small Flajolet-Martin style estimator for low memory.
    """
    def __init__(self, m=64):
        if m & (m - 1) != 0:
            raise ValueError('m must be power of two')
        self.m = m
        self.registers = [0] * m

    def _hash(self, value):
        h = hashlib.sha1(value.encode('utf-8', errors='ignore')).hexdigest()
        return int(h, 16)

    def add(self, value):
        if not value:
            return
        h = self._hash(value)
        idx = h & (self.m - 1)
        # count trailing zeros in remaining bits
        w = h >> (self.m.bit_length() - 1)
        tz = (w & -w).bit_length() - 1 if w != 0 else 0
        if tz + 1 > self.registers[idx]:
            self.registers[idx] = tz + 1

    def estimate(self):
        avg = sum(self.registers) / float(self.m)
        return int((2 ** avg) * self.m)


def trim_counter(counter, topk):
    if len(counter) <= topk:
        return counter
    # keep only top keys
    top = Counter(dict(counter.most_common(topk)))
    return top


def process(path, topk=200, sample_size=500, trim_every=20000):
    missing = Counter()
    totals = 0
    malformed = 0
    top_counters = {
        'country': Counter(),
        'city': Counter(),
        'email_domain': Counter(),
        'website': Counter(),
    }
    phone_plus = 0
    phone_ext = 0
    duplicates_seen = 0
    dup_set_limit = 100000 
    seen_emails = set()
    sample = []
    fm = FMEstimator(m=64)
    date_min = None
    date_max = None
    subs_by_year = Counter()

    with open(path, newline='', encoding='utf-8', errors='replace') as fh:
        reader = csv.DictReader(fh)
        headers = reader.fieldnames
        for row in reader:
            totals += 1
            if row is None:
                malformed += 1
                continue

            # count missing
            for h in headers:
                if (row.get(h) or '').strip() == '':
                    missing[h] += 1

            email = (row.get('Email') or '').strip()
            country = (row.get('Country') or '').strip()
            city = (row.get('City') or '').strip()
            website = (row.get('Website') or '').strip()
            phone1 = (row.get('Phone 1') or '').strip()
            phone2 = (row.get('Phone 2') or '').strip()
            subdate = (row.get('Subscription Date') or '').strip()

            if country:
                top_counters['country'][country] += 1
            if city:
                top_counters['city'][city] += 1
            if email:
                d = domain_from_email(email)
                top_counters['email_domain'][d] += 1
                fm.add(email)
                if len(seen_emails) < dup_set_limit:
                    if email in seen_emails:
                        duplicates_seen += 1
                    else:
                        seen_emails.add(email)

            if website:
                top_counters['website'][clean_website(website)] += 1

            for p in (phone1, phone2):
                if p:
                    if '+' in p:
                        phone_plus += 1
                    if 'x' in p or 'ext' in p.lower():
                        phone_ext += 1

            dt = parse_date(subdate)
            if dt:
                if (date_min is None) or (dt < date_min):
                    date_min = dt
                if (date_max is None) or (dt > date_max):
                    date_max = dt
                subs_by_year[dt.year] += 1

            if len(sample) < sample_size:
                sample.append(row)
            else:
                r = random.randrange(totals)
                if r < sample_size:
                    sample[r] = row

            # trimming to bound memory
            if totals % trim_every == 0:
                for k in top_counters:
                    top_counters[k] = trim_counter(top_counters[k], topk)

    # final trim
    for k in top_counters:
        top_counters[k] = top_counters[k].most_common(topk)

    summary = {
        'total_rows': totals,
        'columns': headers,
        'malformed_rows': malformed,
        'missing_per_column': dict(missing),
        'top_countries': top_counters['country'],
        'top_cities': top_counters['city'],
        'top_email_domains': top_counters['email_domain'],
        'top_websites': top_counters['website'],
        'phone_plus_count': phone_plus,
        'phone_ext_count': phone_ext,
        'approx_distinct_emails': fm.estimate(),
        'exact_duplicates_tracked': duplicates_seen,
        'date_min': date_min.isoformat() if date_min else None,
        'date_max': date_max.isoformat() if date_max else None,
        'subscriptions_by_year': dict(subs_by_year),
        'reservoir_sample_count': len(sample),
    }

    with open('summary_q2.json', 'w', encoding='utf-8') as out:
        json.dump(summary, out, default=str, indent=2)


def main(argv):
    if len(argv) < 2:
        sys.exit(1)
    path = argv[1]
    topk = 200
    sample = 500
    if '--topk' in argv:
        try:
            topk = int(argv[argv.index('--topk') + 1])
        except Exception:
            pass
    if '--sample' in argv:
        try:
            sample = int(argv[argv.index('--sample') + 1])
        except Exception:
            pass

    process(path, topk=topk, sample_size=sample)


if __name__ == '__main__':
    main(sys.argv)
