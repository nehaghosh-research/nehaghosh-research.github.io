# Neha Ghosh: academic portfolio

Built with [Academic Pages](https://github.com/academicpages/academicpages.github.io) (MIT license, see `LICENSE`).

## Edit

- Pages: `_pages/about.md`, `_pages/projects.md`, `_pages/experience.md`
- Sidebar and site settings: `_config.yml`
- Navigation: `_data/navigation.yml`
- Project images: `images/projects/`

## Run locally

```sh
bundle install
npm install
npm run build
bundle exec jekyll serve -l -H localhost
```

Then open <http://localhost:4000>. Restart the server after changing `_config.yml`.
