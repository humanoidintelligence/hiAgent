#!/usr/bin/env bash
# Check every link and #anchor inside the built docs site (.github/docs-site/_site), offline.
# Run after build.sh (from anywhere). Links to other sites are not fetched.
set -euo pipefail
cd "$(dirname "$0")"
export BUNDLE_GEMFILE="$PWD/Gemfile"
# The base path the site was built with: HI_DOCS_BASEURL if set (CI), else _config.yml.
base="${HI_DOCS_BASEURL-$(ruby -ryaml -e 'print YAML.load_file("_config.yml")["baseurl"].to_s')}"
base="${base%/}"
exec bundle exec htmlproofer _site \
  --disable-external \
  --allow-hash-href \
  --no-enforce-https \
  --swap-urls "^${base}/:/" \
  --ignore-urls '/^https?:/,/^mailto:/'
