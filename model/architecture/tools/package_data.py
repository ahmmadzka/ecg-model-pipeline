"""Package accepted raw inputs and portable reference metadata independently of code.

The source is an already prepared data root containing raw/ and reference/.
Only waveforms selected by the frozen cohort, native annotations, and reference
files are included. Existing archives are never overwritten.
"""
from pathlib import Path, PurePosixPath
import argparse, gzip, hashlib, io, json, os, sys, tarfile, time
sys.dont_write_bytecode = True

REFERENCE_FILES = ('COHORT.json', 'TRAINING_RECIPE.json', 'INDEX.json', 'physical.npy')


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8388608), b''):
            digest.update(block)
    return digest.hexdigest()


def encoded(value):
    return json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False).encode('utf8')


def raw_relative(value):
    if not value.startswith('@RAW/'):
        raise ValueError('Accepted waveform must use a portable raw reference')
    rel = PurePosixPath(value[5:])
    if rel.is_absolute() or not rel.parts or '..' in rel.parts or '\\' in str(rel) or ':' in str(rel):
        raise ValueError('Raw reference escapes its data root')
    return rel


def inventory(source):
    source = Path(source).resolve()
    raw, reference = source / 'raw', source / 'reference'
    rows = json.loads((reference / 'COHORT.json').read_text(encoding='utf-8-sig'))
    items = {}

    def add(path, name):
        path = Path(os.path.abspath(path))
        if not path.is_file():
            raise FileNotFoundError(path)
        if name in items and items[name] != path:
            raise RuntimeError('Conflicting package destination: ' + name)
        items[name] = path

    for name in REFERENCE_FILES:
        add(reference / name, 'reference/' + name)
    for path in reference.rglob('*'):
        if path.is_file() and path.name != 'REFERENCE_MANIFEST.json':
            add(path, 'reference/' + path.relative_to(reference).as_posix())
    for row in rows:
        if row['dataset'] == 'sph':
            continue
        for field in ('header_path', 'waveform_path'):
            rel = raw_relative(row[field])
            add(raw.joinpath(*rel.parts), 'raw/' + str(rel))
    add(raw / 'sph/records.tar.gz', 'raw/sph/records.tar.gz')
    for name in ('ptbxl_database.csv', 'scp_statements.csv', 'LICENSE.txt'):
        add(raw / 'ptbxl' / name, 'raw/ptbxl/' + name)
    entries = {
        name: dict(bytes=path.stat().st_size, sha256=sha(path))
        for name, path in sorted(items.items())
    }
    for row in rows:
        if row['dataset'] == 'sph':
            continue
        for field, hash_field in (('header_path', 'header_sha256'), ('waveform_path', 'waveform_sha256')):
            name = 'raw/' + str(raw_relative(row[field]))
            if entries[name]['sha256'] != row[hash_field]:
                raise RuntimeError('Accepted raw identity differs: ' + name)
    expected = {name: entries['reference/' + name]['sha256'] for name in REFERENCE_FILES}
    manifest_path = reference / 'REFERENCE_MANIFEST.json'
    if manifest_path.exists() and json.loads(manifest_path.read_text(encoding='utf-8-sig')) != expected:
        raise RuntimeError('Reference manifest differs from the actual frozen inputs')
    virtual = {'reference/REFERENCE_MANIFEST.json': encoded(expected)}
    for name, blob in virtual.items():
        entries[name] = dict(bytes=len(blob), sha256=hashlib.sha256(blob).hexdigest())
    manifest = dict(
        format='ECG_VM_DATA_v1',
        selection='frozen accepted cohort, native annotations, quality-control audit and reference cache',
        files=dict(sorted(entries.items())),
        trained_weights_included=False,
        cache_reference_not_training_cache=True,
    )
    return items, virtual, manifest


def build(source, output, plan_only=False):
    items, virtual, manifest = inventory(source)
    summary = dict(files=len(manifest['files']), bytes=sum(x['bytes'] for x in manifest['files'].values()), trained_weights_included=False)
    if plan_only:
        print(json.dumps(summary, indent=2))
        return summary
    output = Path(output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError('Refusing to overwrite archive: ' + str(output))
    temporary = output.with_suffix(output.suffix + '.writing')

    def info(name, size):
        entry = tarfile.TarInfo(name)
        entry.size, entry.mode, entry.mtime = size, 0o644, 0
        entry.uid = entry.gid = 0
        entry.uname = entry.gname = ''
        return entry

    with temporary.open('wb') as sink:
        with gzip.GzipFile(filename='', mode='wb', fileobj=sink, compresslevel=1, mtime=0) as compressed:
            with tarfile.open(fileobj=compressed, mode='w|') as archive:
                blob = encoded(manifest)
                archive.addfile(info('DATA_PACKAGE_MANIFEST.json', len(blob)), io.BytesIO(blob))
                for i, (name, entry) in enumerate(manifest['files'].items(), 1):
                    if name in virtual:
                        archive.addfile(info(name, entry['bytes']), io.BytesIO(virtual[name]))
                    else:
                        path = items[name]
                        if path.stat().st_size != entry['bytes']:
                            raise RuntimeError('Input changed during packaging: ' + name)
                        with path.open('rb') as stream:
                            archive.addfile(info(name, entry['bytes']), stream)
                    if i % 1000 == 0:
                        print(json.dumps(dict(phase='PACKAGING', completed=i, total=len(manifest['files']))), flush=True)
        sink.flush()
        os.fsync(sink.fileno())
    os.replace(temporary, output)
    digest = sha(output)
    output.with_suffix(output.suffix + '.sha256').write_text(digest + '  ' + output.name + '\n', encoding='ascii')
    output.with_suffix(output.suffix + '.manifest.json').write_bytes(encoded(manifest))
    receipt = dict(summary, archive_bytes=output.stat().st_size, archive_sha256=digest, time=time.time(), status='PASS')
    output.with_suffix(output.suffix + '.receipt.json').write_bytes(encoded(receipt))
    print(json.dumps(receipt, indent=2), flush=True)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True, help='Prepared data root with raw/ and reference/')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--plan-only', action='store_true')
    args = parser.parse_args()
    if not args.plan_only and args.output is None:
        parser.error('--output is required')
    build(args.source, args.output, args.plan_only)


if __name__ == '__main__':
    main()
