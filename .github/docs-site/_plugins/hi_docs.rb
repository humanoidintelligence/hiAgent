# frozen_string_literal: true

# Build the docs/ folder as it is written for GitHub, without front matter in the .md files.
#
# 1. Every .md file is a page (Jekyll only renders files with front matter, and skips README).
#    Titles and navigation come from `defaults` in _config.yml.
# 2. Each page gets a language (en or zh-CN, from the .zh-CN.md suffix) and a link to its
#    other-language version, for the switch in the page header (_includes/header_custom.html):
#    - lang_alt_url:   the same page in the other language, else that language's home page
#    - hi_anchor_map:  this page's heading ids -> the other page's, matched by position (the
#                      English and Chinese pages have the same headings in the same order)
#    The sidebar and search only show pages in the page's language (_includes/components/site_nav.html,
#    _includes/lunr/custom-index.js); the nav include cache is keyed by language below.
# 3. In the rendered HTML, links and images are rewritten:
#    - foo.md#anchor (a docs page)  -> that page's URL, anchor kept
#    - ../README.md, ../examples/x  -> <repo_url>/blob/<branch>/README.md (outside docs/)
#    - ../assets/x.png (an image)   -> /media/x.png; the repo's assets/ folder is copied there
#    The "English | 简体中文" line under each page title is dropped (the header switch replaces
#    it); other links on that line (GitHub, Changelog) are kept.
# 4. GitHub alerts (> [!TIP]) become Just the Docs callouts.
#
# repo_url is _config.yml `repo_url`, or the HI_DOCS_REPO_URL environment variable when set (the
# Pages workflow sets it to the repo that builds the site, so a private preview links to itself).

require "json"
require "pathname"
require "jekyll-include-cache"

module HiDocs
  ALERT = /\A<p>\[!(NOTE|TIP|IMPORTANT|WARNING|CAUTION)\]\s*/
  ATTR = /(<(?:a|img)\b[^>]*?\s(href|src)=")([^"]+)(")/
  ZH = ".zh-CN.md"
  HOME = { "en" => "index.md", "zh-CN" => "index.zh-CN.md" }.freeze

  def self.repo_url(site)
    (ENV["HI_DOCS_REPO_URL"].to_s.empty? ? site.config["repo_url"] : ENV["HI_DOCS_REPO_URL"]).chomp("/")
  end

  def self.lang(path)
    path.end_with?(ZH) ? "zh-CN" : "en"
  end

  # The same page in the other language: foo.md <-> foo.zh-CN.md.
  def self.counterpart(path)
    path.end_with?(ZH) ? path.delete_suffix(ZH) + ".md" : path.delete_suffix(".md") + ZH
  end

  # Make .md files without front matter into pages.
  class Pages < Jekyll::Generator
    priority :highest

    def generate(site)
      md = site.static_files.select { |f| f.extname == ".md" }
      pages = md.map do |f|
        page = Jekyll::Page.new(site, site.source, File.dirname(f.relative_path).delete_prefix("/"), f.name)
        # Title: _config.yml defaults, else the page's first "# " heading.
        page.data["title"] ||= page.content[/^# (.+)$/, 1]&.strip&.delete("`")
        page.data.merge!(HiDocs.nav_parents(page.path))
        page.data["lang"] = HiDocs.lang(page.path)
        # <meta name="description"> in the page's language (_config.yml hi_i18n).
        page.data["description"] ||= site.config.dig("hi_i18n", page.data["lang"], "description")
        site.pages << page
        page
      end
      site.static_files -= md
      HiDocs.link_languages(site, pages)

      # The repo's assets/ folder (README and docs images), served under /media/.
      assets = File.expand_path("../assets", site.source)
      return unless File.directory?(assets)

      Dir.glob("**/*", base: assets).each do |rel|
        next unless File.file?(File.join(assets, rel))

        site.static_files << MediaFile.new(site, assets, File.dirname(rel), File.basename(rel))
      end
    end
  end

  # Set lang_alt_url and hi_anchor_map on every page (see the top of this file).
  def self.link_languages(site, pages)
    by_path = pages.to_h { |p| [p.path, p] }
    markdown = site.find_converter_instance(Jekyll::Converters::Markdown)
    headings = pages.to_h do |p|
      [p.path, markdown.convert(p.content).scan(/<h([1-6]) id="([^"]+)"/)]
    end

    pages.each do |page|
      other_lang = page.data["lang"] == "en" ? "zh-CN" : "en"
      other = by_path[counterpart(page.path)]
      page.data["lang_alt_url"] = (other || by_path.fetch(HOME[other_lang])).url
      page.data["lang_alt_exact"] = !other.nil?

      mine, theirs = headings[page.path], other && headings[other.path]
      same = theirs && mine.map(&:first) == theirs.map(&:first)
      page.data["hi_anchor_map"] = same ? mine.map(&:last).zip(theirs.map(&:last)).to_h : {}
    end
  end

  # Where a page sits in the navigation. English and Chinese have the same tree, each shown on
  # its own (the sidebar only lists the page's language). hiAgent's docs/ is flat: every page is
  # top-level, so no page has a navigation parent.
  def self.nav_parents(_path)
    {}
  end

  # A file from the repo's assets/ folder, written to _site/media/.
  class MediaFile < Jekyll::StaticFile
    def destination(dest)
      File.join(dest, "media", @dir == "." ? "" : @dir, @name)
    end

    def url
      File.join("/media", @dir == "." ? "" : @dir, @name)
    end
  end

  # Rewrite one href or src from page `page` (path relative to docs/).
  def self.rewrite(site, page, value, by_path)
    return value if value.start_with?("http:", "https:", "mailto:", "#", "/", "{")

    target, anchor = value.split("#", 2)
    return value if target.empty?

    resolved = Pathname.new(File.join(File.dirname(page.path), target)).cleanpath.to_s
    suffix = anchor ? "##{anchor}" : ""
    base = site.config["baseurl"].to_s

    if resolved.start_with?("../assets/")
      "#{base}/media/#{resolved.delete_prefix('../assets/')}"
    elsif resolved.start_with?("../")
      kind = File.extname(resolved).empty? && !resolved.end_with?("LICENSE") ? "tree" : "blob"
      "#{repo_url(site)}/#{kind}/#{site.config['repo_branch'] || 'main'}/#{resolved.delete_prefix('../')}#{suffix}"
    elsif (doc = by_path[resolved])
      "#{base}#{doc.url}#{suffix}"
    else
      value # left as is; the link check reports it
    end
  end

  def self.callouts(html)
    html.gsub(%r{<blockquote>\s*(<p>\[!(NOTE|TIP|IMPORTANT|WARNING|CAUTION)\].*?)</blockquote>}m) do
      inner, alert = Regexp.last_match(1), Regexp.last_match(2)
      body = inner.sub(ALERT, "<p>")
      kind = { "IMPORTANT" => "note", "CAUTION" => "warning" }.fetch(alert, alert.downcase)
      %(<blockquote class="#{kind}">#{body}</blockquote>)
    end
  end

  # Drop the "English | 简体中文" line right under the page title: the block (a <p>, or a <table>
  # since GFM reads the "|" as one) that links to the page's other-language version. Other links
  # in it are kept on a line of their own.
  def self.drop_language_line(page, html)
    other = counterpart(page.path)
    html.sub(%r{(</h1>\s*)(<p>.*?</p>|<table>.*?</table>)}m) do
      head, block = Regexp.last_match(1), Regexp.last_match(2)
      links = block.scan(%r{<a\b[^>]*\shref="([^"]+)"[^>]*>.*?</a>}m)
      targets = links.map { |(href)| Pathname.new(File.join(File.dirname(page.path), href.split("#").first)).cleanpath.to_s }
      next "#{head}#{block}" unless targets.include?(other)

      kept = block.scan(%r{<a\b[^>]*\shref="[^"]+"[^>]*>.*?</a>}m).reject.with_index { |_, i| targets[i] == other }
      kept.empty? ? head : %(#{head}<p class="hi-page-links">#{kept.join(' · ')}</p>)
    end
  end

  # The theme caches the rendered navigation once per build (include_cached), but the sidebar
  # differs by language, so the page's language is part of the cache key.
  module LangCacheKey
    def render(context)
      @hi_lang = context.registers[:page]&.[]("lang")
      super
    end

    private

    def key(path, params)
      "#{super}-#{@hi_lang}"
    end
  end
end

JekyllIncludeCache::Tag.prepend(HiDocs::LangCacheKey)

# The site's _includes/ sits next to this plugin (.github/docs-site/), not in docs/ (the source),
# and Jekyll only looks for includes in the source, so it is added here: after the source's own,
# before the theme's, so components/site_nav.html still overrides the theme's.
Jekyll::Hooks.register :site, :after_init do |site|
  site.includes_load_paths.insert(1, File.expand_path("../_includes", __dir__))
end

# Text the theme's default layout hard-codes, set to the page's language: <html lang>, the skip
# link, Back to top, and the sidebar title link (to that language's home page).
Jekyll::Hooks.register :pages, :post_render do |page|
  lang = page.data["lang"]
  next unless lang && page.output

  site = page.site
  text = site.config.dig("hi_i18n", lang) || {}
  base = site.config["baseurl"].to_s
  out = page.output
  out = out.sub(/<html lang="[^"]*">/, %(<html lang="#{text['html_lang'] || lang}">))
  out = out.sub(%r{(<a class="skip-to-main" href="#main-content">)[^<]*}, "\\1#{text['skip']}") if text["skip"]
  out = out.sub(%r{(<a href="#top" id="back-to-top">)[^<]*}, "\\1#{text['back_to_top']}") if text["back_to_top"]
  if text["home"]
    out = out.sub(%r{<a href="[^"]*" class="site-title lh-tight">}, %(<a href="#{base}#{text['home']}" class="site-title lh-tight">))
  end
  page.output = out
end

Jekyll::Hooks.register :pages, :post_convert do |page|
  next unless page.extname == ".md"

  site = page.site
  by_path = site.pages.to_h { |p| [p.path, p] }
  html = HiDocs.callouts(HiDocs.drop_language_line(page, page.content))
  page.content = html.gsub(HiDocs::ATTR) do
    m = Regexp.last_match
    "#{m[1]}#{HiDocs.rewrite(site, page, m[3], by_path)}#{m[4]}"
  end
end
