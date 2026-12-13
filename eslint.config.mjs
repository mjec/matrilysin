// @ts-check
import js from "@eslint/js";
import globals from "globals";
import tseslint from "typescript-eslint";

export default tseslint.config(
  { ignores: ["node_modules/", ".venv/"] },
  js.configs.recommended,
  {
    files: ["**/*.js"],
    extends: [tseslint.configs.strictTypeChecked],
    languageOptions: {
      sourceType: "commonjs",
      parserOptions: { projectService: true, tsconfigRootDir: import.meta.dirname },
    },
  },
  {
    files: ["cue_plot.js"],
    // Runs in the page, and is require()d by the tests.
    languageOptions: { globals: { ...globals.browser, module: "readonly" } },
  },
  {
    files: ["tests/**/*.js"],
    languageOptions: { globals: globals.node },
  },
);
