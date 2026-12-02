import os
from aavail.api import create_app

app = create_app(os.environ.get("AAVAIL_RUNTIME", "runtime"))

if __name__ == "__main__":
    from waitress import serve
    serve(app, host="0.0.0.0", port=5000, threads=1)
