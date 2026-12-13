#!/usr/bin/env bash
# Build or preview the docs site: the pages are docs/*.md; the config, plugin, includes, styles
# and Gemfile are in this folder, so docs/ holds only the pages.
#
#   .github/docs-site/build.sh            build into .github/docs-site/_site
#   .github/docs-site/build.sh serve      preview at http://127.0.0.1:4000/hiAgent/
#   .github/docs-site/check_links.sh      after a build: every internal link and #anchor
#
# Extra arguments go to jekyll (e.g. --baseurl ""). First time: (cd .github/docs-site && bundle install).
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
cd "$here/../.."   # the repo root: _config.yml's plugins_dir is relative to it
export BUNDLE_GEMFILE="$here/Gemfile"
cmd=build
case "${1:-}" in build|serve) cmd="$1"; shift ;; esac
exec bundle exec jekyll "$cmd" --source docs --destination "$here/_site" --config "$here/_config.yml" "$@"
