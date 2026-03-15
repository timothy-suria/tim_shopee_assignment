import sys
import csv
from collections import Counter, defaultdict
from datetime import datetime
from urllib.parse import urlparse
import json


def clean_website(url):
    if not url:
        return ''
    s = str(url).strip()
    p = urlparse(s)
    net = p.netloc or p.path
    net = net.lstrip('/').split('/')[0]
    if net.startswith('www.'):
        net = net[4:]
    return net.lower()


def domain_from_email(email):
	if not email:
		return ''
	parts = email.split('@')
	return parts[-1].lower() if len(parts) > 1 else ''


def parse_date(s):
	if not s:
		return None
	for fmt in ('%Y-%m-%d', '%Y/%m/%d', '%d-%m-%Y'):
		try:
			return datetime.strptime(s.strip(), fmt).date()
		except Exception:
			continue
	try:
		return datetime.fromisoformat(s.strip()).date()
	except Exception:
		return None


def summarize(csv_path):
	counters = defaultdict(Counter)
	missing = Counter()
	total = 0
	dup_check = defaultdict(set)
	duplicates = Counter()
	malformed_rows = 0
	colnames = None
	date_min = None
	date_max = None
	subscriptions_by_year = Counter()
	subscriptions_by_month = Counter()

	with open(csv_path, newline='', encoding='utf-8', errors='replace') as fh:
		reader = csv.reader(fh)
		try:
			header = next(reader)
		except StopIteration:
			print('Empty CSV')
			return {}
		colnames = header
		# Map header indexes
		idx = {name: i for i, name in enumerate(header)}

		for row in reader:
			total += 1
			if len(row) != len(header):
				malformed_rows += 1
				if len(row) < len(header):
					row = row + [''] * (len(header) - len(row))
				else:
					row = row[:len(header)]

			for i, col in enumerate(header):
				val = row[i].strip()
				if val == '':
					missing[col] += 1
				else:
					counters[col][val] += 1

			# columns
			cust_id = row[idx.get('Customer Id', 1)].strip() if 'Customer Id' in idx else ''
			email = row[idx.get('Email', 9)].strip() if 'Email' in idx else ''
			country = row[idx.get('Country', 6)].strip() if 'Country' in idx else ''
			city = row[idx.get('City', 5)].strip() if 'City' in idx else ''
			first = row[idx.get('First Name', 2)].strip() if 'First Name' in idx else ''
			last = row[idx.get('Last Name', 3)].strip() if 'Last Name' in idx else ''
			website = row[idx.get('Website', 11)].strip() if 'Website' in idx else ''
			phone1 = row[idx.get('Phone 1', 7)].strip() if 'Phone 1' in idx else ''
			phone2 = row[idx.get('Phone 2', 8)].strip() if 'Phone 2' in idx else ''
			subdate = row[idx.get('Subscription Date', 10)].strip() if 'Subscription Date' in idx else ''

			# duplicates
			if cust_id:
				if cust_id in dup_check['Customer Id']:
					duplicates['Customer Id'] += 1
				else:
					dup_check['Customer Id'].add(cust_id)
			if email:
				if email in dup_check['Email']:
					duplicates['Email'] += 1
				else:
					dup_check['Email'].add(email)

			# counts
			if country:
				counters['__country__'][country] += 1
			if city:
				counters['__city__'][city] += 1
			if first:
				counters['__first__'][first] += 1
			if last:
				counters['__last__'][last] += 1
			if email:
				counters['__email_domain__'][domain_from_email(email)] += 1
			if website:
				counters['__website__'][clean_website(website)] += 1
			# phone patterns
			if phone1:
				if '+' in phone1:
					counters['__phone_plus__']['with_plus'] += 1
				if 'x' in phone1 or 'ext' in phone1.lower() or 'extension' in phone1.lower():
					counters['__phone_ext__']['with_ext'] += 1
			if phone2:
				if '+' in phone2:
					counters['__phone_plus__']['with_plus'] += 1
				if 'x' in phone2 or 'ext' in phone2.lower():
					counters['__phone_ext__']['with_ext'] += 1

			# subscription date
			dt = parse_date(subdate)
			if dt:
				if (date_min is None) or (dt < date_min):
					date_min = dt
				if (date_max is None) or (dt > date_max):
					date_max = dt
				subscriptions_by_year[dt.year] += 1
				subscriptions_by_month[f"{dt.year:04d}-{dt.month:02d}"] += 1

	summary = {
		'total_rows': total,
		'columns': colnames,
		'num_columns': len(colnames) if colnames else 0,
		'malformed_rows': malformed_rows,
		'missing_per_column': missing,
		'top_countries': counters['__country__'].most_common(20),
		'top_cities': counters['__city__'].most_common(20),
		'top_first_names': counters['__first__'].most_common(20),
		'top_last_names': counters['__last__'].most_common(20),
		'top_email_domains': counters['__email_domain__'].most_common(20),
		'top_websites': counters['__website__'].most_common(20),
		'duplicates': dict(duplicates),
		'subscription_date_min': date_min.isoformat() if date_min else None,
		'subscription_date_max': date_max.isoformat() if date_max else None,
		'subscriptions_by_year': dict(subscriptions_by_year),
		'subscriptions_by_month_top10': subscriptions_by_month.most_common(10),
		'phone_plus_counts': dict(counters['__phone_plus__']),
		'phone_ext_counts': dict(counters['__phone_ext__']),
	}

	summary['missing_per_column'] = {k: v for k, v in missing.items()}

	# save JSON summary
	with open('summary.json', 'w', encoding='utf-8') as out:
		json.dump(summary, out, indent=2, default=str)

	return summary

def main(argv):
	if len(argv) < 2:
		print('Usage: python parser1.py <path-to-csv>')
		sys.exit(1)
	path = argv[1]
	summarize(path)



if __name__ == '__main__':
	main(sys.argv)


