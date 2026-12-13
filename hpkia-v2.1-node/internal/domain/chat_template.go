// Copyright 2026 HPKIA Authors
// SPDX-License-Identifier: Apache-2.0

package domain

import (
	"encoding/json"
	"strings"
)

// FormatChatPrompt renders standard chat messages into the architecture-specific
// prompt string and returns default stop sequences.
func FormatChatPrompt(arch string, messages []ChatMessage, thinkingMode string) (string, []string) {
	return FormatChatPromptWithTools(arch, messages, nil, thinkingMode)
}

// FormatChatPromptWithTools renders chat messages (including OpenAI "developer",
// "tool", and assistant tool_calls) and optional tool definitions (<tools>...</tools>)
// into the architecture-specific prompt string.
func FormatChatPromptWithTools(arch string, messages []ChatMessage, tools []json.RawMessage, thinkingMode string) (string, []string) {
	a := strings.ToLower(strings.TrimSpace(arch))
	tm := strings.ToLower(strings.TrimSpace(thinkingMode))

	toolsBlock := buildToolsBlock(tools)

	switch a {
	case "llama":
		var sb strings.Builder
		sb.WriteString("<|begin_of_text|>")
		injectedTools := false
		if toolsBlock != "" && (len(messages) == 0 || !isSystemLikeRole(messages[0].Role)) {
			sb.WriteString("<|start_header_id|>system<|end_header_id|>\n\n")
			sb.WriteString(toolsBlock)
			sb.WriteString("<|eot_id|>")
			injectedTools = true
		}
		for _, m := range messages {
			role := normalizeRole(m.Role)
			content := renderMessageContent(m)
			if role == "system" && toolsBlock != "" && !injectedTools {
				if content != "" {
					content += "\n\n" + toolsBlock
				} else {
					content = toolsBlock
				}
				injectedTools = true
			}
			sb.WriteString("<|start_header_id|>")
			sb.WriteString(role)
			sb.WriteString("<|end_header_id|>\n\n")
			sb.WriteString(content)
			sb.WriteString("<|eot_id|>")
		}
		sb.WriteString("<|start_header_id|>assistant<|end_header_id|>\n\n")
		return sb.String(), []string{"<|eot_id|>", "<|end_of_text|>"}

	default:
		// ChatML (qwen2, qwen3, qwen2moe, mistral fallback)
		var sb strings.Builder
		injectedTools := false
		if toolsBlock != "" && (len(messages) == 0 || !isSystemLikeRole(messages[0].Role)) {
			sb.WriteString("<|im_start|>system\n")
			sb.WriteString(toolsBlock)
			sb.WriteString("<|im_end|>\n")
			injectedTools = true
		}
		for _, m := range messages {
			role := normalizeRole(m.Role)
			content := renderMessageContent(m)
			if role == "system" && toolsBlock != "" && !injectedTools {
				if content != "" {
					content += "\n\n" + toolsBlock
				} else {
					content = toolsBlock
				}
				injectedTools = true
			}
			sb.WriteString("<|im_start|>")
			sb.WriteString(role)
			sb.WriteString("\n")
			sb.WriteString(content)
			sb.WriteString("<|im_end|>\n")
		}
		sb.WriteString("<|im_start|>assistant\n")
		// Qwen3 defaults to non-thinking mode unless thinkingMode == "on" so API
		// calls remain fast and strictly matched to benchmark /no_think behavior.
		if a == "qwen3" && tm != "on" {
			sb.WriteString("<think>\n\n</think>\n\n")
		}
		return sb.String(), []string{"<|im_end|>", "<|endoftext|>"}
	}
}

func isSystemLikeRole(role string) bool {
	r := strings.ToLower(strings.TrimSpace(role))
	return r == "system" || r == "developer"
}

func normalizeRole(role string) string {
	switch strings.ToLower(strings.TrimSpace(role)) {
	case "developer", "system":
		return "system"
	case "tool":
		return "user"
	case "assistant":
		return "assistant"
	default:
		return "user"
	}
}

func renderMessageContent(m ChatMessage) string {
	r := strings.ToLower(strings.TrimSpace(m.Role))
	if r == "tool" {
		return "<tool_response>\n" + m.Content + "\n</tool_response>"
	}
	if r == "assistant" && len(m.ToolCalls) > 0 {
		var sb strings.Builder
		if m.Content != "" {
			sb.WriteString(m.Content)
		}
		for _, tc := range m.ToolCalls {
			if sb.Len() > 0 {
				sb.WriteString("\n")
			}
			var argsRaw json.RawMessage
			if json.Valid([]byte(tc.Function.Arguments)) {
				argsRaw = json.RawMessage(tc.Function.Arguments)
			} else {
				b, _ := json.Marshal(tc.Function.Arguments)
				argsRaw = b
			}
			payload, _ := json.Marshal(struct {
				Name      string          `json:"name"`
				Arguments json.RawMessage `json:"arguments"`
			}{
				Name:      tc.Function.Name,
				Arguments: argsRaw,
			})
			sb.WriteString("<tool_call>\n")
			sb.Write(payload)
			sb.WriteString("\n</tool_call>")
		}
		return sb.String()
	}
	return m.Content
}

func buildToolsBlock(tools []json.RawMessage) string {
	if len(tools) == 0 {
		return ""
	}
	var sb strings.Builder
	sb.WriteString("# Tools\n\n")
	sb.WriteString("You may call one or more functions to assist with the user query.\n\n")
	sb.WriteString("You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n")
	for _, t := range tools {
		trimmed := strings.TrimSpace(string(t))
		if trimmed == "" {
			continue
		}
		sb.WriteString(trimmed)
		sb.WriteString("\n")
	}
	sb.WriteString("</tools>\n\n")
	sb.WriteString("For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n")
	sb.WriteString("<tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call>")
	return sb.String()
}
