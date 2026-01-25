from flask import Flask, request, redirect, url_for, render_template_string, jsonify
from datetime import datetime, timezone
import os
import json
from threading import Lock

app = Flask(__name__)

# In-memory storage for received entries
entries = []
entries_lock = Lock()

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")

def ensure_data_dir():
	if not os.path.exists(DATA_DIR):
		os.makedirs(DATA_DIR, exist_ok=True)

def daily_file_path(dt: datetime) -> str:
	ensure_data_dir()
	date_str = dt.strftime("%Y-%m-%d")
	return os.path.join(DATA_DIR, f"entries-{date_str}.jsonl")

def persist_entry(entry: dict) -> None:
	now = datetime.now(timezone.utc)
	path = daily_file_path(now)
	try:
		with open(path, "a", encoding="utf-8") as f:
			f.write(json.dumps(entry, ensure_ascii=False) + "\n")
	except Exception as e:
		pass

def load_entries_for_date(dt: datetime) -> list[dict]:
	"""Load all entries for a UTC date from the JSONL file."""
	path = daily_file_path(dt)
	out: list[dict] = []
	if os.path.exists(path):
		try:
			with open(path, "r", encoding="utf-8") as f:
				for line in f:
					line = line.strip()
					if not line:
						continue
					try:
						out.append(json.loads(line))
					except json.JSONDecodeError:
						continue
		except OSError:
			out = []
	return out

TABLE_TEMPLATE = """
<!doctype html>
<html lang="en">
	<head>
		<meta charset="utf-8">
		<meta name="viewport" content="width=device-width, initial-scale=1">
		<title>Received Data</title>
		<style>
			body { font-family: system-ui, -apple-system, Segoe UI, Roboto, Arial, sans-serif; margin: 24px; }
			h1 { margin: 0 0 12px; }
			.actions { margin-bottom: 12px; }
			table { border-collapse: collapse; width: 100%; }
			th, td { border: 1px solid #ddd; padding: 8px; text-align: left; }
			th { background: #f5f5f5; }
			tr:nth-child(even) { background: #fafafa; }
			code { background: #f0f0f0; padding: 2px 6px; border-radius: 4px; }
			.empty { color: #666; font-style: italic; }
		</style>
	</head>
	<body>
		<h1>Tabulka výsledků</h1>
		<div class="actions">
			<form method="post" action="{{ url_for('clear') }}" style="display:inline">
				<button type="submit">Clear table</button>
			</form>
		</div>
		{% if entries and entries|length > 0 %}
		<table>
			<thead>
				<tr>
					<th>#</th>
					<th>Number</th>
					<th>Confidence</th>
					<th>Timestamp</th>
				</tr>
			</thead>
			<tbody>
				{% for e in entries %}
				<tr>
					<td>{{ loop.index }}</td>
					<td>{{ e.get('number') }}</td>
					<td>{{ '{:.4f}'.format(e.get('confidence')) if e.get('confidence') is not none else '' }}</td>
					<td>{{ e.get('timestamp') }}</td>
				</tr>
				{% endfor %}
			</tbody>
		</table>
		{% else %}
			<p class="empty">No entries yet. POST JSON to <code>{{ url_for('receive', _external=True) }}</code>.</p>
		{% endif %}
	</body>
</html>
"""


@app.get("/")
def index():
		with entries_lock:
				# Show newest first
				ordered = list(reversed(entries))
		return render_template_string(TABLE_TEMPLATE, entries=ordered)


@app.post("/receive")
def receive():
		if not request.is_json:
				return jsonify({"error": "Expected application/json"}), 400

		payload = request.get_json(silent=True) or {}
		number = payload.get("number")
		confidence = payload.get("confidence")
		timestamp = payload.get("timestamp")

		# Basic validation
		if number is None or confidence is None or timestamp is None:
				return jsonify({
						"error": "Missing required fields",
						"required": ["number", "confidence", "timestamp"],
				}), 400

		entry = {
				"number": number,
				"confidence": confidence,
				"timestamp": timestamp,
		}

		with entries_lock:
				entries.append(entry)
		persist_entry(entry)

		return jsonify({"status": "ok"}), 200


@app.post("/clear")
def clear():
		with entries_lock:
				entries.clear()
		return redirect(url_for("index"))

@app.get("/results")
def results():
	date_q = request.args.get("date")
	resp_format = request.args.get("format")
	if date_q:
		try:
			dt = datetime.strptime(date_q, "%Y-%m-%d").replace(tzinfo=timezone.utc)
		except ValueError:
			return jsonify({"error": "Invalid date format. Use YYYY-MM-DD."}), 400
	else:
		dt = datetime.now(timezone.utc)

	out = load_entries_for_date(dt)

	if resp_format == "json":
		return jsonify({
			"date": dt.strftime("%Y-%m-%d"),
			"count": len(out),
			"vysledky": out,
		})

	ordered = list(reversed(out))
	return render_template_string(TABLE_TEMPLATE, entries=ordered)

def run(host="0.0.0.0", port=8000):
		app.run(host=host, port=port, debug=True)

if __name__ == "__main__":
		run()

