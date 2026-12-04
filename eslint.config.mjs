import js from "@eslint/js";
import globals from "globals";
import localRules from "./scripts/eslint-local-rules.mjs";

export default [
  {
    ignores: [
      "node_modules/**",
      "dist-demo/**",
      "dist/**",
      "dist-dev/**",
      "export/**",
      "reports/**",
      "coverage/**",
      "**/__pycache__/**",
    ],
  },
  js.configs.recommended,
  {
    files: ["**/*.mjs", "**/*.js", "**/*.jsx"],
    plugins: { local: localRules },
    languageOptions: {
      ecmaVersion: 2024,
      sourceType: "module",
      parserOptions: { ecmaFeatures: { jsx: true } },
      globals: {
        ...globals.node,
        ...globals.browser,
        ...globals.serviceworker,
      },
    },
    rules: {
      "local/no-comments": "error",
      "no-unused-vars": ["error", { args: "none", caughtErrors: "none", ignoreRestSiblings: true }],
      "no-empty": ["error", { allowEmptyCatch: true }],
      "no-constant-condition": ["error", { checkLoops: false }],
      eqeqeq: ["error", "smart"],
      "prefer-const": "error",
      "no-var": "error",
    },
  },
  {
    files: ["test/**/*.mjs", "spec/**/*.mjs", "fuzz/**/*.mjs", "scripts/**/*.mjs"],
    rules: {
      "no-unused-vars": ["error", { args: "none", caughtErrors: "none", ignoreRestSiblings: true }],
    },
  },
];
