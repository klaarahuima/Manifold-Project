# Web demo

Static page, `index.html` plus the images and numbers in `data/`.

To make the data (trains the models, takes a while on CPU):

    python scripts/export_demo.py

To try it locally (it has to be served, opening the file directly doesn't work):

    python -m http.server -d app 8000

and open http://localhost:8000. To upload it to a Hugging Face Space:

    python scripts/deploy_space.py --repo-id <user>/<space-name>
