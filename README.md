# Niru ML site

The public site for Niru ML: plain HTML and one stylesheet, with no build step
and no JavaScript of its own. Everything served lives in `docs/`.

- `docs/index.html`, `docs/about/index.html` and `docs/404.html` are the pages.
  Each carries the same header and footer, so a change to either goes in all
  three.
- Each page's head carries JSON-LD naming the site, the organization and, on
  About, the founder. Keep it in step with the page text.
- `docs/style.css` holds every rule. Dark mode follows the reader's system
  setting.
- `docs/fonts/` holds Source Serif 4 (latin subset, upright and italic) under
  the SIL Open Font License.
- `docs/social-card.png` is the image link previews show. Its source is
  `brand/social-card.html`.
- `docs/_headers` and `docs/_redirects` are read by Cloudflare Pages, which
  serves `docs/` from `main` as the project `niru-site`.
- Cloudflare adds the Web Analytics beacon as it serves a page. Its email
  address obfuscation would hide the address from crawlers and from readers
  without JavaScript, so each address sits between `<!--email_off-->` and
  `<!--/email_off-->`. The Content-Security-Policy in `docs/_headers` allows
  same-origin scripts and the beacon, and nothing else.

To preview locally:

```sh
python3 -m http.server -d docs 8000
```

To render the social card after changing its source:

```sh
nix shell nixpkgs#chromium nixpkgs#imagemagick --command sh -c '
  chromium --headless --hide-scrollbars --force-device-scale-factor=1 \
    --allow-file-access-from-files --virtual-time-budget=3000 --window-size=1200,630 \
    --screenshot=/tmp/social-card.png "file://$PWD/brand/social-card.html" &&
  magick /tmp/social-card.png -strip -colors 64 PNG8:docs/social-card.png'
```

What the site may say is set by the Niru ML brief. While Niru ML is in stealth
it says that, gives a contact address and carries the About page, with no
results, figures or method detail.
