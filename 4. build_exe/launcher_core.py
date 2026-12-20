import os
import sys
import threading
import time
import webbrowser


def get_app_dir():
    """Return the directory containing FontFinder_core.exe (or this script)."""
    if getattr(sys, 'frozen', False):
        return os.path.dirname(sys.executable)
    return os.path.dirname(os.path.abspath(__file__))


def main():
    app_dir = get_app_dir()
    if app_dir not in sys.path:
        sys.path.insert(0, app_dir)

    import flask_app

    # Resolve font_hash.json and templates/ next to the exe first, then _MEIPASS fallback
    meipass = getattr(sys, '_MEIPASS', app_dir)

    font_path = os.path.join(app_dir, 'font_hash.json')
    if not os.path.isfile(font_path):
        font_path = os.path.join(meipass, 'font_hash.json')

    templates_dir = os.path.join(app_dir, 'templates')
    if not os.path.isdir(templates_dir):
        templates_dir = os.path.join(meipass, 'templates')

    flask_app.FONT_DATA_PATH = font_path
    flask_app.app.template_folder = templates_dir
    # Reset Flask's cached_property jinja_loader so it uses the updated template_folder
    flask_app.app.__dict__.pop('jinja_loader', None)

    host = os.environ.get('FONTFINDER_HOST', '127.0.0.1')
    port = int(os.environ.get('FONTFINDER_PORT', '5000'))
    url = f'http://{host}:{port}'

    print(f'[FontFinder] Using font database: {font_path}')
    print(f'[FontFinder] Using templates:     {templates_dir}')
    print(f'[FontFinder] Starting server at   {url}')
    print('[FontFinder] Press Ctrl+C to stop.')

    if os.environ.get('FONTFINDER_NO_BROWSER', '0') != '1':
        def open_browser():
            time.sleep(1.2)
            try:
                webbrowser.open(url)
            except Exception:
                pass

        threading.Thread(target=open_browser, daemon=True).start()

    flask_app.app.run(
        host=host,
        port=port,
        debug=False,
        use_reloader=False,
        threaded=True,
    )


if __name__ == '__main__':
    main()
