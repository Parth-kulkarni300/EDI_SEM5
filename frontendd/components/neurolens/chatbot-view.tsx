'use client'

import { Bot, Send, User } from 'lucide-react'
import { type FormEvent, useEffect, useRef, useState } from 'react'
import { fetchChatStatus, sendChatMessage } from '@/lib/neurolens/api'
import type { ChatMessage, ConnectionSettings, Prediction } from '@/lib/neurolens/types'
import { cn } from '@/lib/utils'

type ChatbotViewProps = {
  connection: ConnectionSettings
  prediction: Prediction | null
}

const STARTER_PROMPTS = [
  'Why did Grad-CAM highlight this brain region?',
  'What does my Parkinson’s percentage mean?',
  'How does my prescription or medical history relate?',
  'What follow-up tests should I ask a neurologist about?',
]

function formatReply(text: string) {
  return text.split('\n\n').map((para, idx) => (
    <p key={idx} className="leading-relaxed">
      {para.split('**').map((chunk, i) =>
        i % 2 === 1 ? (
          <strong key={i} className="font-semibold text-white">
            {chunk}
          </strong>
        ) : (
          chunk
        ),
      )}
    </p>
  ))
}

export function ChatbotView({ connection, prediction }: ChatbotViewProps) {
  const [providerLabel, setProviderLabel] = useState('Checking…')
  const [messages, setMessages] = useState<ChatMessage[]>([
    {
      id: 'welcome',
      role: 'assistant',
      text: prediction
        ? `I have loaded your MRI screening (**${prediction.probPdPct}% PD likelihood**, primary Grad-CAM focus: **${prediction.saliencySummary?.peak_region ?? 'Substantia Nigra'}**). Ask any question about your scan results, highlighted brain areas, or clinical context.`
        : 'Hello. Upload an MRI scan on the Home screen and I can answer detailed questions grounded in your scan results, Grad-CAM hotspots, and medical history.',
      timestamp: 'Now',
    },
  ])
  const [input, setInput] = useState('')
  const [isSending, setIsSending] = useState(false)
  const scrollRef = useRef<HTMLDivElement | null>(null)

  useEffect(() => {
    void fetchChatStatus(connection).then((res) => {
      setProviderLabel(res.configured ? `${res.provider} AI Connected` : res.provider)
    })
  }, [connection])

  async function handleSend(textToSend: string) {
    const trimmed = textToSend.trim()
    if (!trimmed || isSending) return

    const userMsg: ChatMessage = {
      id: `${Date.now()}-u`,
      role: 'user',
      text: trimmed,
      timestamp: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }),
    }

    const updatedHistory = [...messages, userMsg]
    setMessages(updatedHistory)
    setInput('')
    setIsSending(true)

    const { reply, provider } = await sendChatMessage(connection, trimmed, updatedHistory, prediction)
    if (provider) setProviderLabel(provider)

    const assistantMsg: ChatMessage = {
      id: `${Date.now()}-a`,
      role: 'assistant',
      text: reply,
      timestamp: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }),
    }
    setMessages((prev) => [...prev, assistantMsg])
    setIsSending(false)

    setTimeout(() => {
      scrollRef.current?.scrollTo({ top: scrollRef.current.scrollHeight, behavior: 'smooth' })
    }, 50)
  }

  function onSubmit(e: FormEvent) {
    e.preventDefault()
    void handleSend(input)
  }

  return (
    <div className="mx-auto flex h-[calc(100dvh-7.5rem)] max-w-4xl flex-col gap-4">
      {/* Context Header */}
      <div className="glass-panel flex flex-wrap items-center justify-between gap-3 rounded-2xl px-5 py-3.5">
        <div className="flex items-center gap-3">
          <div className="flex size-9 items-center justify-center rounded-lg border border-white/10 bg-white/[0.05] text-blue-400">
            <Bot className="size-5" />
          </div>
          <div>
            <h2 className="text-sm font-semibold text-slate-100">NeuroLens Clinical Assistant</h2>
            <p className="text-xs text-slate-400">
              Answers grounded in your uploaded MRI scan, Grad-CAM attribution, and prescriptions
            </p>
          </div>
        </div>
        <div className="flex items-center gap-2">
          <span className="rounded-full border border-white/10 bg-white/[0.04] px-3 py-1 font-mono text-[11px] text-slate-300">
            {providerLabel}
          </span>
          {prediction ? (
            <span className="rounded-full border border-blue-500/30 bg-blue-500/10 px-3 py-1 font-mono text-[11px] text-blue-300">
              {prediction.probPdPct}% PD · {prediction.subjectId}
            </span>
          ) : null}
        </div>
      </div>

      {/* Chat Messages */}
      <div ref={scrollRef} className="glass-panel flex-1 space-y-4 overflow-y-auto rounded-2xl p-5">
        {messages.map((m) => (
          <div
            key={m.id}
            className={cn('flex items-start gap-3', m.role === 'user' ? 'flex-row-reverse' : 'flex-row')}
          >
            <div
              className={cn(
                'flex size-8 shrink-0 items-center justify-center rounded-lg border',
                m.role === 'user'
                  ? 'border-blue-500/30 bg-blue-600/20 text-blue-200'
                  : 'border-white/10 bg-white/[0.05] text-slate-300',
              )}
            >
              {m.role === 'user' ? <User className="size-4" /> : <Bot className="size-4" />}
            </div>
            <div
              className={cn(
                'max-w-[82%] space-y-2 rounded-xl px-4 py-3 text-sm',
                m.role === 'user'
                  ? 'border border-blue-500/25 bg-blue-600/20 text-slate-100'
                  : 'glass-card text-slate-200',
              )}
            >
              <div className="space-y-2">{formatReply(m.text)}</div>
              <p className="text-[11px] text-slate-500">{m.timestamp}</p>
            </div>
          </div>
        ))}

        {isSending ? (
          <div className="flex items-center gap-3 text-xs text-slate-400">
            <div className="flex size-8 items-center justify-center rounded-lg border border-white/10 bg-white/[0.05] text-slate-300">
              <Bot className="size-4 animate-pulse" />
            </div>
            <span className="glass-card rounded-xl px-4 py-2.5">Reviewing MRI context…</span>
          </div>
        ) : null}
      </div>

      {/* Quick Prompts + Input */}
      <div className="space-y-3">
        <div className="flex flex-wrap gap-2">
          {STARTER_PROMPTS.map((q) => (
            <button
              key={q}
              type="button"
              onClick={() => void handleSend(q)}
              className="rounded-full border border-white/10 bg-white/[0.04] px-3 py-1.5 text-xs text-slate-300 transition hover:border-blue-500/40 hover:bg-blue-500/10 hover:text-white"
            >
              {q}
            </button>
          ))}
        </div>

        <form onSubmit={onSubmit} className="glass-panel flex items-center gap-2 rounded-xl p-2">
          <input
            type="text"
            value={input}
            onChange={(e) => setInput(e.target.value)}
            placeholder="Ask a question about your MRI results, symptoms, or next steps…"
            className="h-10 min-w-0 flex-1 bg-transparent px-3 text-sm text-white placeholder:text-slate-500 focus:outline-none"
          />
          <button
            type="submit"
            disabled={!input.trim() || isSending}
            className="inline-flex h-9 items-center gap-2 rounded-lg bg-blue-600 px-4 text-sm font-semibold text-white transition hover:bg-blue-500 disabled:opacity-40"
          >
            Send
            <Send className="size-3.5" />
          </button>
        </form>
      </div>
    </div>
  )
}
