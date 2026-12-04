function commentRemovalRange(text, comment) {
  const start = comment.range[0];
  const end = comment.range[1];
  const lineStart = text.lastIndexOf("\n", start - 1) + 1;
  const before = text.slice(lineStart, start);
  const lineBreakIndex = text.indexOf("\n", end);
  const lineEnd = lineBreakIndex === -1 ? text.length : lineBreakIndex;
  const after = text.slice(end, lineEnd);
  if (before.trim() === "" && after.trim() === "") {
    const stripEnd = lineBreakIndex === -1 ? text.length : lineBreakIndex + 1;
    return [lineStart, stripEnd];
  }
  const openContainer = before.match(/\{\s*$/);
  const closeContainer = after.match(/^\s*\}/);
  if (openContainer !== null && closeContainer !== null) {
    const braceStart = lineStart + before.length - openContainer[0].length;
    const braceEnd = end + closeContainer[0].length;
    return [braceStart, braceEnd];
  }
  const trailingSpace = before.length - before.trimEnd().length;
  return [start - trailingSpace, end];
}

const noComments = {
  meta: {
    type: "problem",
    docs: { description: "bans every comment in the tree" },
    schema: [],
    messages: {
      banned:
        "comments are banned here: put the explanation in a name, a test, a commit message or docs/, not beside the code",
    },
  },
  create(context) {
    return {
      Program() {
        for (const comment of context.sourceCode.getAllComments()) {
          if (comment.type === "Shebang") continue;
          context.report({ node: comment, messageId: "banned" });
        }
      },
    };
  },
};

const stripComments = {
  meta: {
    type: "problem",
    docs: { description: "removes every comment; the autofix counterpart of no-comments" },
    schema: [],
    fixable: "code",
    messages: { banned: "comments are banned here" },
  },
  create(context) {
    const text = context.sourceCode.text;
    return {
      Program() {
        for (const comment of context.sourceCode.getAllComments()) {
          if (comment.type === "Shebang") continue;
          const range = commentRemovalRange(text, comment);
          context.report({
            node: comment,
            messageId: "banned",
            fix(fixer) {
              return fixer.replaceTextRange(range, "");
            },
          });
        }
      },
    };
  },
};

export default {
  meta: { name: "wasmtune-local-rules" },
  rules: { "no-comments": noComments, "strip-comments": stripComments },
};
