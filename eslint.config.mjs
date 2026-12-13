// @ts-check
import js from "@eslint/js";
import stylistic from "@stylistic/eslint-plugin";
import globals from "globals";
import tseslint from "typescript-eslint";

export default tseslint.config(
  { ignores: ["node_modules/", ".venv/"] },
  js.configs.recommended,
  {
    // Prettier formats code to 120 columns but never rewraps comments: they
    // are wrapped at 80, and fail over 90, like the Python's (ruff's W505).
    files: ["**/*.js", "**/*.mjs"],
    plugins: { "@stylistic": stylistic },
    rules: {
      "@stylistic/max-len": [
        "error",
        {
          code: 120,
          comments: 90,
          ignoreUrls: true,
          ignoreStrings: true,
          ignoreTemplateLiterals: true,
          ignoreRegExpLiterals: true,
        },
      ],
    },
  },
  {
    files: ["**/*.js"],
    extends: [tseslint.configs.strictTypeChecked],
    languageOptions: {
      sourceType: "commonjs",
      parserOptions: { projectService: true, tsconfigRootDir: import.meta.dirname },
    },
    rules: {
      "@typescript-eslint/restrict-template-expressions": ["error", { allowNumber: true }],
    },
  },
  {
    files: ["src/matrilysin/plot.js"],
    // Runs in the page, and is require()d by the tests.
    languageOptions: { globals: { ...globals.browser, module: "readonly" } },
  },
  {
    files: ["tests/**/*.js"],
    languageOptions: { globals: globals.node },
    rules: {
      // The tests are CommonJS, like the script they require.
      "@typescript-eslint/no-require-imports": "off",
      // node:test's test() returns a promise the runner already waits on.
      "@typescript-eslint/no-floating-promises": [
        "error",
        { allowForKnownSafeCalls: [{ from: "package", package: "node:test", name: "test" }] },
      ],
    },
  },
);
