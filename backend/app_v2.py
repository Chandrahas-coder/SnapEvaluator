import io, json, sqlite3, os
from pathlib import Path
from datetime import datetime, timezone

from flask import Flask, request, jsonify, send_file, send_from_directory, abort

try:
    from .extractor import orient_and_crop, extract_marksheet, image_hash, FIELD_NAMES, sort_fields, compute_totals
except ImportError:
    from extractor import orient_and_crop, extract_marksheet, image_hash, FIELD_NAMES, sort_fields, compute_totals

ROOT=Path(__file__).resolve().parent.parent
BASE=Path(__file__).resolve().parent
UPLOADS=BASE/'uploads'; UPLOADS.mkdir(parents=True,exist_ok=True)
DATA=BASE/'data'; DATA.mkdir(parents=True,exist_ok=True)
DB=DATA/'marksheets.sqlite3'
FRONTEND=ROOT/'frontend'

app=Flask(__name__)
app.config['MAX_CONTENT_LENGTH']=int(os.getenv('MAX_UPLOAD_MB','500'))*1024*1024


def connect():
    db=sqlite3.connect(DB); db.row_factory=sqlite3.Row
    db.execute('PRAGMA foreign_keys=ON')
    return db


def now(): return datetime.now(timezone.utc).isoformat()


def initialize():
    with connect() as db:
        db.executescript('''
        CREATE TABLE IF NOT EXISTS batches (id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT, created_at TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS papers (
          id INTEGER PRIMARY KEY AUTOINCREMENT, batch_id INTEGER NOT NULL REFERENCES batches(id),
          source_name TEXT NOT NULL, page INTEGER NOT NULL DEFAULT 1, roll_number TEXT,
          status TEXT NOT NULL, "values" TEXT NOT NULL DEFAULT '{}', confidence TEXT NOT NULL DEFAULT '{}',
          flags TEXT NOT NULL DEFAULT '[]', bboxes TEXT NOT NULL DEFAULT '{}', image_path TEXT NOT NULL,
          image_hash TEXT NOT NULL, created_at TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS papers_batch ON papers(batch_id);
        CREATE INDEX IF NOT EXISTS papers_roll ON papers(batch_id,roll_number);
        ''')
initialize()


def allowed(filename):
    return Path(filename).suffix.lower() in {'.jpg','.jpeg','.png','.pdf'}


def decode_pages(filename, raw):
    suffix=Path(filename).suffix.lower()
    if suffix=='.pdf':
        try:
            import fitz
        except Exception:
            return [],'PDF support requires PyMuPDF'
        doc=fitz.open(stream=raw,filetype='pdf')
        pages=[]
        for page in doc:
            pix=page.get_pixmap(matrix=fitz.Matrix(2,2),alpha=False)
            pages.append(pix.tobytes('jpg'))
        return pages,None
    if suffix in {'.jpg','.jpeg','.png'}:
        return [raw],None
    return [],'unsupported_file'


@app.get('/')
def home(): return send_from_directory(FRONTEND,'index.html')
@app.get('/<path:filename>')
def asset(filename):
    if filename in {'style.css','script.js','app.js','app.css','favicon.ico'}:
        return send_from_directory(FRONTEND,filename)
    abort(404)

@app.get('/api/health')
def health(): return jsonify(ok=True,fields=FIELD_NAMES)

@app.post('/api/upload')
def upload():
    files=request.files.getlist('files')
    if not files: return jsonify(error='Choose one or more JPG, PNG or PDF files.'),400
    valid=[f for f in files if allowed(f.filename)]
    if not valid: return jsonify(error='No supported JPG, PNG or PDF files found.'),400
    with connect() as db:
        cur=db.execute('INSERT INTO batches(name,created_at) VALUES(?,?)',('Marksheet Bundle',now())); batch_id=cur.lastrowid
    processed=[]
    for upload in valid:
        raw=upload.read(); pages,error=decode_pages(upload.filename,raw)
        if error:
            processed.append({'source':upload.filename,'error':error})
            continue
        for page_index,page_raw in enumerate(pages,1):
            cropped,detection=orient_and_crop(page_raw)
            if cropped is None:
                processed.append({'source':upload.filename,'page':page_index,'error':detection})
                continue
            digest=image_hash(cropped)
            original=UPLOADS/f'b{batch_id}_{len(processed)+1}_{upload.filename.rsplit(".",1)[0]}_p{page_index}.jpg'
            original.write_bytes(cropped)
            extraction=extract_marksheet(cropped)
            roll=extraction['roll_number']
            flags=list(extraction['flagged'])
            with connect() as db:
                duplicate=False
                if roll:
                    duplicate=db.execute('SELECT 1 FROM papers WHERE batch_id=? AND roll_number=? AND status=?',(batch_id,roll,'READY')).fetchone() is not None
                if duplicate: flags.append('Duplicate roll number detected')
                status='READY'
                db.execute('''INSERT INTO papers(batch_id,source_name,page,roll_number,status,"values",confidence,flags,bboxes,image_path,image_hash,created_at)
                              VALUES(?,?,?,?,?,?,?,?,?,?,?,?)''',(batch_id,upload.filename,page_index,roll,status,
                              json.dumps(extraction['values']),json.dumps(extraction['confidence']),json.dumps(flags),
                              json.dumps(extraction['bboxes']),str(original),digest,now()))
            processed.append({'source':upload.filename,'page':page_index,'roll_number':roll,'status':'READY' if status=='READY' else 'REVIEW'})
    with connect() as db:
        papers=db.execute('SELECT id,status FROM papers WHERE batch_id=?',(batch_id,)).fetchall()
    return jsonify(batch_id=batch_id,total=len(papers),processed=processed)

@app.get('/api/batches')
def batches():
    with connect() as db:
        rows=db.execute('''SELECT b.*, COUNT(p.id) AS paper_count,
        SUM(CASE WHEN p.status='REVIEW' THEN 1 ELSE 0 END) AS review_count
        FROM batches b LEFT JOIN papers p ON p.batch_id=b.id GROUP BY b.id ORDER BY b.id DESC''').fetchall()
    return jsonify([dict(r) for r in rows])

def _fill_missing_rolls(papers_list):
    """Insert absent zero/empty rows for any skipped roll numbers in a sequence (e.g. 95, 97 -> 96)."""
    import re
    by_prefix = {}
    existing = set()
    for p in papers_list:
        r = (p.get('roll_number') or '').strip()
        if not r:
            continue
        existing.add(r)
        m = re.match(r'^(.*?)(\d+)$', r)
        if m:
            prefix, digits = m.group(1), m.group(2)
            key = (prefix, len(digits))
            by_prefix.setdefault(key, []).append(int(digits))

    absent_rows = []
    empty_totals = compute_totals({})
    for (prefix, width), nums in by_prefix.items():
        if len(nums) < 2:
            continue
        lo, hi = min(nums), max(nums)
        if hi - lo > 200:
            continue
        for n in range(lo, hi + 1):
            roll = f'{prefix}{n:0{width}d}'
            if roll not in existing:
                existing.add(roll)
                absent_rows.append({
                    'id': None,
                    'roll_number': roll,
                    'absent': True,
                    'status': 'ABSENT',
                    'values': dict(empty_totals),
                    'flags': [],
                    'confidence': {},
                })
    combined = papers_list + absent_rows
    combined.sort(key=lambda x: (x.get('roll_number') is None, str(x.get('roll_number') or ''), x.get('id') or 0))
    return combined


@app.get('/api/batches/<int:batch_id>/papers')
def paper_rows(batch_id):
    with connect() as db:
        rows=db.execute('SELECT * FROM papers WHERE batch_id=? ORDER BY roll_number IS NULL, roll_number, id',(batch_id,)).fetchall()
    result=[]
    all_fields=set()
    for r in rows:
        item=dict(r); item['values']=compute_totals(json.loads(item['values'])); item['confidence']=json.loads(item['confidence'])
        item['flags']=json.loads(item['flags']); item['bboxes']=json.loads(item['bboxes'])
        item['absent']=False
        all_fields.update(item['values'].keys())
        result.append(item)
    result=_fill_missing_rolls(result)
    return jsonify(papers=result,fields=sort_fields(all_fields))

@app.get('/api/papers/<int:paper_id>/image')
def paper_image(paper_id):
    with connect() as db:
        row=db.execute('SELECT image_path FROM papers WHERE id=?',(paper_id,)).fetchone()
    if not row or not Path(row['image_path']).exists(): abort(404)
    return send_file(row['image_path'],mimetype='image/jpeg')

@app.post('/api/papers/<int:paper_id>/resolve')
def resolve(paper_id):
    data=request.get_json(silent=True) or {}
    roll=str(data.get('roll_number','')).strip()
    if not roll: return jsonify(error='Enter the exact roll number.'),400
    values=data.get('values')
    if not isinstance(values,dict): return jsonify(error='All corrected values must be an object.'),400
    with connect() as db:
        paper=db.execute('SELECT * FROM papers WHERE id=?',(paper_id,)).fetchone()
        if not paper: return jsonify(error='Paper not found.'),404
        current=json.loads(paper['values'])
        cleaned={}
        for field in FIELD_NAMES:
            val=values.get(field,current.get(field))
            if val in (None,'',' '): cleaned[field]=None
            else:
                try:
                    cleaned[field]=float(val)
                except (TypeError,ValueError): return jsonify(error=f'Invalid value for {field}.'),400
        duplicate=db.execute("SELECT id FROM papers WHERE batch_id=? AND roll_number=? AND id<>? AND status='READY'",
                             (paper['batch_id'],roll,paper_id)).fetchone()
        if duplicate: return jsonify(error='That roll number is already assigned. Confirm whether this is a duplicate paper.'),409
        db.execute('UPDATE papers SET roll_number=?,"values"=?,status=\'READY\',flags=\'[]\' WHERE id=?',(roll,json.dumps(cleaned),paper_id))
    return jsonify(ok=True)

@app.patch('/api/papers/<int:paper_id>/values')
def update_values(paper_id):
    data=request.get_json(silent=True) or {}
    field=str(data.get('field','')); value=data.get('value')
    with connect() as db:
        paper=db.execute('SELECT roll_number,"values",status,flags FROM papers WHERE id=?',(paper_id,)).fetchone()
        if not paper: return jsonify(error='Paper not found.'),404
        if field=='roll_number':
            roll=str(value or '').strip() or None
            flags=[f for f in json.loads(paper['flags']) if not f.lower().startswith('roll number')]
            status='READY' if (roll and not flags) else 'REVIEW'
            db.execute('UPDATE papers SET roll_number=?,status=?,flags=? WHERE id=?',(roll,status,json.dumps(flags),paper_id))
            return jsonify(ok=True,roll_number=roll,status=status)
        if not field: return jsonify(error='Unknown marksheet field.'),400
        values=json.loads(paper['values'])
        if value in (None,'',' '): values[field]=None
        else:
            try: values[field]=float(value)
            except (TypeError,ValueError): return jsonify(error='Value must be numeric.'),400
        values=compute_totals(values)
        flags=[f for f in json.loads(paper['flags']) if f != field and not f.startswith(field+':')]
        status='READY' if (paper['roll_number'] and not flags) else paper['status']
        db.execute('UPDATE papers SET "values"=?,status=?,flags=? WHERE id=?',(json.dumps(values),status,json.dumps(flags),paper_id))
    return jsonify(ok=True,status=status,values=values)

@app.get('/api/batches/<int:batch_id>/export')
def export_batch(batch_id):
    try:
        from .export import build_marksheet
    except ImportError:
        from export import build_marksheet
    with connect() as db:
        rows=db.execute("SELECT * FROM papers WHERE batch_id=? ORDER BY roll_number IS NULL, roll_number, id",(batch_id,)).fetchall()
    if not rows:
        return jsonify(error='No papers in this bundle yet.'),404
    records=[]
    for r in rows:
        records.append({'roll_number':r['roll_number'],'values':compute_totals(json.loads(r['values'])),'flags':json.loads(r['flags']),'absent':False})
    records=_fill_missing_rolls(records)
    output=build_marksheet(records)
    return send_file(output,as_attachment=True,download_name=f'marksheet_bundle_{batch_id}.xlsx',mimetype='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet')

if __name__=='__main__':
    app.run(host=os.getenv('HOST','127.0.0.1'),port=int(os.getenv('PORT','5000')),debug=os.getenv('FLASK_DEBUG','0')=='1')
