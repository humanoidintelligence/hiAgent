{%- comment -%}
  Runs inside the theme's search index loop (assets/js/just-the-docs.js), once per entry of
  search-data.json. Entries in the other language are left out, so search only finds pages in the
  language of the page being read (<html lang>, set by _plugins/hi_docs.rb). Chinese pages are the
  ones whose URL has zh-CN in it (foo.zh-CN.html, /zh-CN/, /setup/zh-CN/).
{%- endcomment -%}
if (/(^|[\/.])zh-CN([\/.#]|$)/.test(docs[i].relUrl) !== (document.documentElement.lang === 'zh-CN')) continue;
