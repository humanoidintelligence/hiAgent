#!/usr/bin/env bash
# Check every link and #anchor inside the built docs site (docs/_site), offline.
# Run from docs/ after `bundle exec jekyll build`. Links to other sites are not fetched.
set -euo pipefail
cd "$(dirname "$0")"
# The base path the site was built with: HI_DOCS_BASEURL if set (CI), else _config.yml.
base="${HI_DOCS_BASEURL-$(ruby -ryaml -e 'print YAML.load_file("_config.yml")["baseurl"].to_s')}"
base="${base%/}"
exec bundle exec htmlproofer _site \
  --disable-external \
  --allow-hash-href \
  --no-enforce-https \
  --swap-urls "^${base}/:/" \
  --ignore-urls '/^https?:/,/^mailto:/'
