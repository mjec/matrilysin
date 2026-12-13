// @ts-check
import js from "@eslint/js";
import globals from "globals";
import tseslint from "typescript-eslint";

export default tseslint.config(
  { ignores: ["node_modules/", ".venv/"] },
  js.configs.recommended,
  {
    files: ["cue_plot.js"],
    extends: [tseslint.configs.strictTypeChecked],
    languageOptions: {
      sourceType: "script",
      globals: { ...globals.browser, module: "readonly" },
      parserOptions: { projectService: true, tsconfigRootDir: import.meta.dirname },
    },
  },
  {
    files: ["tests/**/*.js"],
    languageOptions: { sourceType: "commonjs", globals: globals.node },
  },
);
