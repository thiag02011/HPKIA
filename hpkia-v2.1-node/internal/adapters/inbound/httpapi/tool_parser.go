// Copyright 2026 HPKIA Authors
// SPDX-License-Identifier: Apache-2.0

package httpapi

import (
	"encoding/json"
	"fmt"
	"strings"

	"hpkia/internal/domain"
)

const (
	openTag  = "<tool_call>"
	closeTag = "</tool_call>"
)

// toolCallStreamParser incrementally separates normal assistant text from
// <tool_call>{...}</tool_call> blocks during token-by-token SSE streaming.
type toolCallStreamParser struct {
	buf       strings.Builder
	inTool    bool
	callIndex int
	idPrefix  string
	emittedTC int
}

func newToolCallStreamParser(idPrefix string) *toolCallStreamParser {
	return &toolCallStreamParser{idPrefix: idPrefix}
}

func (p *toolCallStreamParser) Feed(tok string, onText func(string) error, onToolCall func(idx int, tc domain.ToolCall) error) error {
	p.buf.WriteString(tok)
	return p.drain(false, onText, onToolCall)
}

func (p *toolCallStreamParser) Flush(onText func(string) error, onToolCall func(idx int, tc domain.ToolCall) error) error {
	return p.drain(true, onText, onToolCall)
}

func (p *toolCallStreamParser) HasToolCalls() bool {
	return p.emittedTC > 0
}

func (p *toolCallStreamParser) drain(eof bool, onText func(string) error, onToolCall func(idx int, tc domain.ToolCall) error) error {
	for {
		s := p.buf.String()
		if s == "" {
			return nil
		}
		if !p.inTool {
			idx := strings.Index(s, openTag)
			if idx >= 0 {
				if idx > 0 {
					if err := onText(s[:idx]); err != nil {
						return err
					}
				}
				p.buf.Reset()
				p.buf.WriteString(s[idx+len(openTag):])
				p.inTool = true
				continue
			}
			if !eof {
				keep := trailingPrefixLen(s, openTag)
				emitLen := len(s) - keep
				if emitLen > 0 {
					if err := onText(s[:emitLen]); err != nil {
						return err
					}
					p.buf.Reset()
					p.buf.WriteString(s[emitLen:])
				}
				return nil
			}
			p.buf.Reset()
			return onText(s)
		}

		// Inside <tool_call>...</tool_call>
		idx := strings.Index(s, closeTag)
		if idx >= 0 {
			rawJSON := strings.TrimSpace(s[:idx])
			p.buf.Reset()
			p.buf.WriteString(s[idx+len(closeTag):])
			p.inTool = false
			if tc, ok := parseToolCallJSON(rawJSON, p.idPrefix, p.callIndex); ok {
				if err := onToolCall(p.callIndex, tc); err != nil {
					return err
				}
				p.callIndex++
				p.emittedTC++
			} else if rawJSON != "" {
				if err := onText(openTag + rawJSON + closeTag); err != nil {
					return err
				}
			}
			continue
		}
		if eof {
			rawJSON := strings.TrimSpace(s)
			p.buf.Reset()
			p.inTool = false
			if tc, ok := parseToolCallJSON(rawJSON, p.idPrefix, p.callIndex); ok {
				if err := onToolCall(p.callIndex, tc); err != nil {
					return err
				}
				p.callIndex++
				p.emittedTC++
			} else if s != "" {
				return onText(openTag + s)
			}
			return nil
		}
		return nil
	}
}

func trailingPrefixLen(s, tag string) int {
	maxCheck := len(tag) - 1
	if len(s) < maxCheck {
		maxCheck = len(s)
	}
	for n := maxCheck; n >= 1; n-- {
		if strings.HasSuffix(s, tag[:n]) {
			return n
		}
	}
	return 0
}

func parseToolCallJSON(raw string, idPrefix string, idx int) (domain.ToolCall, bool) {
	if raw == "" {
		return domain.ToolCall{}, false
	}
	var obj struct {
		Name      string          `json:"name"`
		Arguments json.RawMessage `json:"arguments"`
	}
	if err := json.Unmarshal([]byte(raw), &obj); err != nil || strings.TrimSpace(obj.Name) == "" {
		return domain.ToolCall{}, false
	}
	argsStr := "{}"
	trimmed := strings.TrimSpace(string(obj.Arguments))
	if trimmed != "" && trimmed != "null" {
		var alreadyStr string
		if err := json.Unmarshal(obj.Arguments, &alreadyStr); err == nil {
			argsStr = alreadyStr
		} else {
			argsStr = trimmed
		}
	}
	return domain.ToolCall{
		ID:   fmt.Sprintf("call_%s_%d", idPrefix, idx),
		Type: "function",
		Function: domain.ToolCallFunction{
			Name:      obj.Name,
			Arguments: argsStr,
		},
	}, true
}

func extractToolCalls(fullText, idPrefix string) (string, []domain.ToolCall) {
	p := newToolCallStreamParser(idPrefix)
	var text strings.Builder
	var calls []domain.ToolCall
	_ = p.Feed(fullText, func(s string) error {
		text.WriteString(s)
		return nil
	}, func(_ int, tc domain.ToolCall) error {
		calls = append(calls, tc)
		return nil
	})
	_ = p.Flush(func(s string) error {
		text.WriteString(s)
		return nil
	}, func(_ int, tc domain.ToolCall) error {
		calls = append(calls, tc)
		return nil
	})
	return strings.TrimSpace(text.String()), calls
}
