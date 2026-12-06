import { defineConfig } from "blume";

export default defineConfig({
  title: "torch-rechub",
  description: "A lightweight PyTorch framework for recommendation systems with ranking, matching, multi-task, and serving workflows.",
  content: { root: "content" },
  deployment: { site: "https://datawhalechina.github.io", base: "/torch-rechub" },
  logo: { image: { light: "/img/logo.png", dark: "/img/logo.png", alt: "Torch-RecHub" }, text: "torch-rechub" },
  github: { owner: "datawhalechina", repo: "torch-rechub", branch: "main", dir: "docs" },
  theme: { accent: { light: "#563882", dark: "#d4b9ff" } },
  seo: {
    metatags: { "theme-color": "#563882" },
    sitemap: { alternates: true },
    software: {
      name: "Torch-RecHub",
      license: "MIT",
      sameAs: [
        "https://github.com/datawhalechina/torch-rechub",
        "https://pypi.org/project/torch-rechub/",
      ],
    },
  },
  ai: { openInChat: ["claude", "chatgpt", "cursor"] },
  agents: {
    llmsTxt: {
      details: [
        "Install the PyPI package with `python -m pip install torch-rechub` and import it as `torch_rechub`. To run the bundled examples and sample datasets, follow the source installation instructions.",
        "For Torch-RecHub questions, start with the [installation guide](./guide/install.md), [model selection guide](./models/intro.md), [Python API reference](./api/api.md), or [hands-on tutorials](./tutorials/intro.md).",
        "中文文档：[安装与设备配置](./zh/guide/install.md)、[模型选型](./zh/models/intro.md)、[Python API 参考](./zh/api/api.md)、[实战教程](./zh/tutorials/intro.md)。",
      ].join("\n\n"),
    },
  },
  toc: { minHeadingLevel: 2, maxHeadingLevel: 3 },
  i18n: {
    defaultLocale: "en",
    locales: [{ code: "en", label: "English" }, { code: "zh", label: "中文" }],
  },
  navigation: {
    sidebar: { display: "flat" },
    tabs: [
      { label: { en: "Getting Started", zh: "快速开始" }, path: "/guide", href: "/guide/intro" },
      { label: { en: "Core", zh: "核心组件" }, path: "/core", href: "/core/intro" },
      { label: { en: "Models", zh: "模型库" }, path: "/models", href: "/models/intro" },
      { label: { en: "Tools", zh: "工具" }, path: "/tools", href: "/tools/intro" },
      { label: { en: "Serving", zh: "部署" }, path: "/serving", href: "/serving/intro" },
      { label: { en: "Tutorials", zh: "教程" }, path: "/tutorials", href: "/tutorials/intro" },
      { label: { en: "API", zh: "API" }, path: "/api", href: "/api/api" },
      { label: { en: "Community", zh: "社区" }, path: "/community", href: "/community/faq" },
      { label: { en: "Blog", zh: "博客" }, path: "/blog", href: "/blog/match" },
    ],
  },
});
