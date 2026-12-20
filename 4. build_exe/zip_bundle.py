import os
import sys
import zipfile


def zip_directory(src_dir: str, out_zip: str) -> None:
    src_dir = os.path.abspath(src_dir)
    out_zip = os.path.abspath(out_zip)
    os.makedirs(os.path.dirname(out_zip), exist_ok=True)

    file_count = 0
    with zipfile.ZipFile(out_zip, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for root, _, files in os.walk(src_dir):
            for fname in files:
                full_path = os.path.join(root, fname)
                rel_path = os.path.relpath(full_path, src_dir)
                zf.write(full_path, rel_path)
                file_count += 1

    size_mb = os.path.getsize(out_zip) / (1024 * 1024)
    print(f'[zip_bundle] Packed {file_count} files -> {out_zip} ({size_mb:.2f} MB)')


if __name__ == '__main__':
    if len(sys.argv) != 3:
        print('Usage: python zip_bundle.py <src_dir> <out_zip>')
        sys.exit(1)
    zip_directory(sys.argv[1], sys.argv[2])
