"use client"

import { Text } from "@langchain/macaw-components/Text"
import { useState, useEffect, useCallback, useRef, useMemo } from "react"
import type { ChatComposerInputHandle } from "@langchain/macaw-components/ChatComposer"
import type { ClientProfile } from "@/lib/hooks"
import { readRun, shareRun, type LangSmithAuth } from "@/lib/api/langsmith"
import type { Message, ImageAttachment } from "@/lib/types"
import { createUserMessage, generateMessageId } from "@/lib/utils/chat"
import { keepUnsyncedLocalMessages, restoreThreadMessages } from "@/lib/utils/chat/history"
import { failActiveRun, settleInterruptedMessages } from "@/lib/utils/chat/presentation"
import { claimInitialPrompt, getAttachedTextLength, limitComposerInput } from "@/lib/utils/chat/composer-state"
import { truncate } from "@/lib/utils/string"
import { useStreamHandler, useFeedback, useChatState } from "@/lib/hooks/chat"
import { useAuth } from "@/lib/auth"
import type { AuthRegion } from "@/lib/auth"
import { trackEvent, useAnalyticsContext } from "@/components/providers/segment-provider"
import { useFileUpload, useVoiceInput } from "@/lib/hooks/files"
import { MessageList, MessageListSkeleton } from "./message-list"
import { WelcomeScreen } from "./features/welcome-screen"
import { ChatInput } from "./chat-input"
import { createLangGraphClient } from "@/lib/api/langgraph-client"
import { LANGGRAPH_API_URL } from "@/lib/constants/api"
import {
  INPUT_TOO_LONG_MESSAGE,
  MAX_INPUT_CHARS,
} from "@/lib/constants/features"

interface ChatInterfaceProps {
  showToolCalls?: boolean
  threadId: string
  userId: string | null
  authToken: string | null
  authRegion?: AuthRegion
  onThreadUpdate?: (threadId: string, title: string, lastMessage: string, client?: ClientProfile, messageCount?: number) => void
  /**
   * Called once the backend has created the run for a thread's first message,
   * so the thread is recorded in history even if the answer never finishes
   * (Stop, switching threads, reload or closing the tab mid-answer).
   */
  onThreadStarted?: (threadId: string, firstUserMessage: string) => void
  onThreadNotFound?: () => void
  isNewThread?: boolean
  customTitle?: string | null
  /** Pre-fill or auto-send a message. Use with autoSend to control behavior. */
  initialMessage?: string | null
  /** If true, initialMessage is sent immediately. If false, it just populates the input. */
  autoSend?: boolean
  /** Called after auto-send completes (use to clear URL params, etc.) */
  onInitialMessageSent?: () => void
}

interface QueuedMessage {
  content: string
  files: ImageAttachment[]
  userMessage: Message
}

interface ActiveRun {
  runId?: string
  assistantMessageId: string
  cancelRequested?: boolean
  /** Set only for a thread's first message: its text, for onThreadStarted. */
  firstUserMessage?: string
}


/** Standing notice under every conversation (Shamik approved the mock, Dec 1). */
export const AI_DISCLAIMER =
  "AI answers can be wrong. Check the linked docs, and contact support for billing, account or legal questions."

export function ChatInterface({
  showToolCalls = false,
  threadId,
  userId,
  authToken,
  authRegion,
  onThreadUpdate,
  onThreadStarted,
  onThreadNotFound,
  initialMessage,
  customTitle,
  isNewThread = false,
  autoSend = false,
  onInitialMessageSent,
}: ChatInterfaceProps) {
  // ============================================================================
  // State Management
  // ============================================================================

  const [messages, setMessages] = useState<Message[]>([])

  // UI state with reducer
  const { state: uiState, dispatch: uiDispatch, setInput } = useChatState(threadId)
  const [inputError, setInputError] = useState<string | null>(null)
  const inputLengthRef = useRef(uiState.input.length)

  // File upload state
  const {
    attachedFiles,
    uploadError,
    isDragging,
    handleFileSelect,
    handlePaste,
    handleDrop,
    handleDragOver,
    handleDragLeave,
    removeFile,
    clearFiles,
  } = useFileUpload({
    getInputLength: () => inputLengthRef.current,
  })
  const attachedTextLength = getAttachedTextLength(attachedFiles)
  const attachedTextLengthRef = useRef(attachedTextLength)
  attachedTextLengthRef.current = attachedTextLength

  // Message queue for sending while AI is responding
  const messageQueueRef = useRef<QueuedMessage[]>([])
  const isProcessingQueueRef = useRef(false)
  const [queuedMessagesDisplay, setQueuedMessagesDisplay] = useState<{ content: string; id: string }[]>([])

  // Track the "base" input text (before voice input started + finalized transcripts)
  const baseInputRef = useRef(uiState.input)

  const setLimitedInput = useCallback((value: string) => {
    const limited = limitComposerInput(value, attachedTextLengthRef.current, MAX_INPUT_CHARS)
    // Upload completion can occur before the next render, so expose typed input immediately.
    inputLengthRef.current = limited.value.length
    setInputError(limited.overLimit ? INPUT_TOO_LONG_MESSAGE : null)
    setInput(limited.value)
  }, [setInput])

  // Voice input - append transcribed text to current input
  const {
    isListening: isVoiceListening,
    isSupported: isVoiceSupported,
    error: voiceError,
    interimTranscript,
    toggleListening: handleVoiceToggle,
  } = useVoiceInput({
    onTranscript: (text) => {
      // When final transcript comes in, add it to the base and update input
      const newBase = baseInputRef.current ? `${baseInputRef.current} ${text}` : text
      const maxInputLength = Math.max(0, MAX_INPUT_CHARS - attachedTextLength)
      const cappedBase = newBase.slice(0, maxInputLength)
      baseInputRef.current = cappedBase
      if (newBase.length > maxInputLength) {
        setInputError(INPUT_TOO_LONG_MESSAGE)
      }
      setInput(cappedBase)
    },
  })

  // Update base input ref when user types manually (not from voice)
  useEffect(() => {
    // Only update base if we're not listening or interim hasn't changed
    // This prevents overwriting during voice input
    if (!isVoiceListening && !interimTranscript) {
      baseInputRef.current = uiState.input
    }
  }, [uiState.input, isVoiceListening, interimTranscript])

  // Combine base input with interim transcript for display
  const displayInput = isVoiceListening && interimTranscript
    ? (baseInputRef.current ? `${baseInputRef.current} ${interimTranscript}` : interimTranscript)
    : uiState.input
  const maxDisplayInputLength = Math.max(0, MAX_INPUT_CHARS - attachedTextLength)
  const cappedDisplayInput = displayInput.slice(0, maxDisplayInputLength)
  inputLengthRef.current = cappedDisplayInput.length

  // Custom toggle that captures current input as base when starting
  const toggleVoiceListening = useCallback(() => {
    if (!isVoiceListening) {
      // Starting - capture current input as base
      baseInputRef.current = uiState.input
    }
    handleVoiceToggle()
  }, [isVoiceListening, uiState.input, handleVoiceToggle])

  // ============================================================================
  // Refs
  // ============================================================================

  // Create a ref to control stream interruption
  const shouldInterruptRef = useRef(false)
  const activeRunRef = useRef<ActiveRun | null>(null)

  // File input ref for triggering file selection
  const fileInputRef = useRef<HTMLInputElement>(null)

  // Textarea ref for auto-focus
  const textareaRef = useRef<ChatComposerInputHandle>(null)

  // Track previous loading state to detect completion of AI response
  const prevIsLoadingRef = useRef(false)

  // ============================================================================
  // User Information
  // ============================================================================

  // Get user information for tracking in LangSmith
  const { user } = useAuth()

  // Create stable client instance with the current thread owner's credential.
  const client = useMemo(() => {
    if (!authToken) {
      return null
    }

    return createLangGraphClient(authToken, authRegion)
  }, [authRegion, authToken])

  const langsmithAuth = useMemo<LangSmithAuth>(
    () => ({ token: authToken, region: authRegion }),
    [authToken, authRegion]
  )

  // Memoize user metadata to prevent unnecessary re-renders
  const userEmail = useMemo(
    () => user?.email || userId || null,
    [user?.email, userId]
  )
  const userName = useMemo(
    () =>
      user?.user_metadata?.full_name ||
      user?.email ||
      (userId ? `Guest ${userId.slice(0, 8)}` : null),
    [user?.email, user?.user_metadata?.full_name, userId]
  )

  const handleRunCreated = useCallback((runId: string) => {
    if (!activeRunRef.current) return
    activeRunRef.current.runId = runId

    const firstUserMessage = activeRunRef.current.firstUserMessage
    if (firstUserMessage !== undefined) {
      activeRunRef.current.firstUserMessage = undefined
      onThreadStarted?.(threadId, firstUserMessage)
    }

    if (activeRunRef.current.cancelRequested && client) {
      void client.runs.cancel(threadId, runId).catch((error) => {
        console.warn("Unable to cancel LangGraph run:", error)
      })
    }
  }, [client, threadId, onThreadStarted])

  // ============================================================================
  // Custom Hooks
  // ============================================================================

  const { getAnonymousId } = useAnalyticsContext()

  const { processStream } = useStreamHandler({
    client,
    threadId,
    setMessages,
    shouldInterruptRef,
    onRunCreated: handleRunCreated,
    userId,
    userEmail,
    userName,
    getSegmentAnonymousId: getAnonymousId,
    auth: langsmithAuth,
  })

  const {
    feedbackComment,
    showCommentInput,
    handleFeedback,
    handleSubmitComment,
    handleCancelComment,
    handleToggleComment,
    setFeedbackComment,
  } = useFeedback({
    messages,
    setMessages,
    auth: langsmithAuth,
    threadId,
  })

  // ============================================================================
  // Effects
  // ============================================================================

  // Restore draft when switching threads
  useEffect(() => {
    if (typeof window === 'undefined') return

    // Check if there's an initial message (from ticket page, etc.)
    // If so, let that take precedence on first load
    if (initialMessage && !uiState.hasAutoSent) {
      return
    }

    const draft = localStorage.getItem(`draft-${threadId}`)
    if (draft) {
      setLimitedInput(draft)
    } else {
      // Clear input when switching to thread with no draft
      setLimitedInput('')
    }
  }, [threadId, initialMessage, uiState.hasAutoSent, setLimitedInput])

  // Track if we've sent a message on the current thread to skip unnecessary reloads
  const hasSentMessageRef = useRef<string | null>(null)

  // Load conversation history when threadId changes
  useEffect(() => {
    // Capture the current threadId to prevent race conditions
    const currentThreadId = threadId

    const loadThreadHistory = async () => {
      // Effect replay must not erase a prompt already auto-sent on a new thread.
      if (hasSentMessageRef.current === currentThreadId) {
        uiDispatch({ type: 'SET_LOADING_THREAD', payload: false })
        return
      }

      // Skip loading for new threads - they don't exist in backend yet
      if (isNewThread) {
        console.log('New thread detected - skipping backend load')
        setMessages([])
        uiDispatch({ type: 'SET_LOADING_THREAD', payload: false })
        return
      }

      if (!LANGGRAPH_API_URL) {
        console.error("Missing NEXT_PUBLIC_LANGGRAPH_API_URL; cannot load thread history")
        uiDispatch({ type: 'SET_LOADING_THREAD', payload: false })
        return
      }

      // Wait for client to be ready (userId must be loaded first)
      if (!client) {
        console.log('Client not ready yet (waiting for userId)')
        uiDispatch({ type: 'SET_LOADING_THREAD', payload: false })
        return
      }

      try {
        console.log('Loading thread history for:', currentThreadId)
        const state = await client.threads.getState(currentThreadId).catch((err) => {
          // 403 means auth issue (shouldn't happen after our fixes, but handle gracefully)
          if (err?.response?.status === 403 || err?.status === 403) {
            console.error('Authorization error loading thread:', err)
            // Notify parent to navigate to most recent thread
            onThreadNotFound?.()
            return null
          }

          // 404 means thread doesn't exist OR user doesn't have access
          if (err?.response?.status === 404 || err?.status === 404) {
            console.log('Thread not found (404) - may not exist or access denied')
            // Notify parent to navigate to most recent thread
            onThreadNotFound?.()
            return null
          }

          // Other errors - log but continue with empty thread
          console.error('Error fetching thread state:', err)
          return null
        })

        if (!state) {
          // Thread doesn't exist or wasn't accessible - start fresh
          console.log('No thread state found - starting with empty thread')
          setMessages([])
          uiDispatch({ type: 'SET_LOADING_THREAD', payload: false })
          return
        }

        const threadMessages = (state.values as any)?.messages || []
        if (threadMessages.length === 0) {
          // Thread exists but has no messages - clear messages
          console.log('Thread exists but has no messages')
          setMessages([])
          uiDispatch({ type: 'SET_LOADING_THREAD', payload: false })
          return
        }

        const convertedMessages = restoreThreadMessages(threadMessages, threadId)

        console.log(`SUCCESS: Loaded ${convertedMessages.length} messages from thread history`)

        // Only set messages if we're still on the same thread (prevent race conditions)
        if (currentThreadId === threadId) {
          // Merge with existing messages to preserve client-side metadata (shareUrl, usageMetadata, thinkingDuration)
          // This prevents race conditions where generateShareLink() updates get overwritten by history reload
          setMessages(prev => {
            // Build lookup maps by message ID, runId, and content hash (for matching when IDs differ)
            // Client-generated IDs differ from backend IDs, and backend doesn't always have runId
            const existingById = new Map(
              prev.map(m => [m.id, m])
            )
            const existingByRunId = new Map(
              prev.filter(m => m.runId).map(m => [m.runId!, m])
            )
            // Match by role + content prefix (first 100 chars) as fallback when IDs don't match
            const existingByContent = new Map(
              prev.filter(m => m.role === 'assistant').map(m => [
                `${m.role}:${m.content.slice(0, 100)}`,
                { shareUrl: m.shareUrl, usageMetadata: m.usageMetadata, thinkingDuration: m.thinkingDuration, runId: m.runId }
              ])
            )

            const restored = convertedMessages.map((msg) => {
              // Try to find existing metadata by ID first, then by runId, then by content
              const existingByIdMatch = existingById.get(msg.id)
              const existingByRunIdMatch = msg.runId ? existingByRunId.get(msg.runId) : undefined
              const contentKey = `${msg.role}:${msg.content.slice(0, 100)}`
              const existingByContentMatch = msg.role === 'assistant' ? existingByContent.get(contentKey) : undefined
              const exactMatch = existingByIdMatch || existingByRunIdMatch
              const existing = exactMatch || existingByContentMatch

              if (existing) {
                return {
                  ...msg,
                  // Preserve runId from existing if backend doesn't have it
                  runId: msg.runId || existing.runId,
                  shareUrl: msg.shareUrl || existing.shareUrl,
                  usageMetadata: msg.usageMetadata || existing.usageMetadata,
                  thinkingDuration: msg.thinkingDuration ?? existing.thinkingDuration,
                  // Execution/attachment state needs an exact identity match;
                  // a repeated answer prefix is only a trace-metadata fallback.
                  ...(exactMatch ? {
                    toolCalls: msg.toolCalls?.length ? msg.toolCalls : exactMatch.toolCalls,
                    subgraphOutputs: msg.subgraphOutputs?.length ? msg.subgraphOutputs : exactMatch.subgraphOutputs,
                    thinkingSteps: msg.thinkingSteps?.length ? msg.thinkingSteps : exactMatch.thinkingSteps,
                    images: msg.images?.length ? msg.images : exactMatch.images,
                    status: msg.status ?? exactMatch.status,
                    wasInterrupted: msg.wasInterrupted ?? exactMatch.wasInterrupted,
                  } : {}),
                }
              }
              return msg
            })
            // A message sent while this load was in flight isn't in the
            // snapshot yet: keep it (and its streaming reply) visible.
            return hasSentMessageRef.current === currentThreadId
              ? keepUnsyncedLocalMessages(restored, prev, activeRunRef.current?.assistantMessageId)
              : restored
          })
          uiDispatch({ type: 'SET_LOADING_THREAD', payload: false })
        } else {
          console.log(`Discarding messages for ${currentThreadId} - now on ${threadId}`)
          return
        }

        // Fetch metadata from LangSmith for messages that have runIds but missing metadata
        // Use Promise.all to batch all updates and prevent race conditions
        const messagesNeedingMetadata = convertedMessages.filter(
          (msg): msg is Message & { runId: string } =>
            !!msg.runId && msg.role === 'assistant' && (!msg.usageMetadata || !msg.shareUrl)
        )

        if (messagesNeedingMetadata.length > 0) {
          const metadataUpdates = await Promise.all(
            messagesNeedingMetadata.map(async (msg) => {
              try {
                console.log(`Fetching metadata from LangSmith for message ${msg.id} with runId ${msg.runId}`)

                let usageMetadata = msg.usageMetadata
                let thinkingDuration = msg.thinkingDuration
                let shareUrl = msg.shareUrl

                if (!msg.usageMetadata) {
                  const run = await readRun(msg.runId, threadId, langsmithAuth)

                  if (run) {
                    usageMetadata = {
                      input_tokens: run.prompt_tokens || 0,
                      output_tokens: run.completion_tokens || 0,
                      total_tokens: run.total_tokens || 0,
                      input_cost: (run as any).prompt_cost || 0,
                      output_cost: (run as any).completion_cost || 0,
                      total_cost: (run as any).total_cost || 0,
                    }

                    thinkingDuration = run.end_time && run.start_time
                      ? new Date(run.end_time).getTime() - new Date(run.start_time).getTime()
                      : undefined
                  }
                }

                if (!msg.shareUrl) {
                  try {
                    shareUrl = await shareRun(msg.runId, threadId, langsmithAuth)
                  } catch {
                    // Share URL might not exist yet, that's ok
                  }
                }

                if (!usageMetadata && !thinkingDuration && !shareUrl) {
                  return null
                }

                return {
                  messageId: msg.id,
                  usageMetadata,
                  thinkingDuration,
                  shareUrl,
                }
              } catch (error) {
                console.log(`Could not fetch metadata for run ${msg.runId}:`, error)
                return null
              }
            })
          )

          // Apply all metadata updates in a single state update
          // Check thread ID again to prevent race conditions
          if (currentThreadId === threadId) {
            const validUpdates = metadataUpdates.filter((u): u is NonNullable<typeof u> => u !== null)
            if (validUpdates.length > 0) {
              setMessages(prev => prev.map(m => {
                const update = validUpdates.find(u => u.messageId === m.id)
                return update
                  ? {
                      ...m,
                      usageMetadata: update.usageMetadata || m.usageMetadata,
                      thinkingDuration: update.thinkingDuration || m.thinkingDuration,
                      shareUrl: update.shareUrl || m.shareUrl,
                    }
                  : m
              }))
            }
          }
        }
      } catch (error) {
        console.error("Unexpected error loading thread history:", error)
        uiDispatch({ type: 'SET_LOADING_THREAD', payload: false })
      }
    }

    // Start loading state
    console.log('Thread ID changed to:', threadId)
    uiDispatch({ type: 'SET_LOADING_THREAD', payload: true })

    // Clear the "sent message" flag if we're switching to a completely different thread
    // (but keep it if it's the same thread - that's the case we want to skip reload)
    if (hasSentMessageRef.current && hasSentMessageRef.current !== threadId) {
      hasSentMessageRef.current = null
    }

    // Load new thread immediately
    loadThreadHistory()
  }, [threadId, client, uiDispatch, isNewThread, langsmithAuth])


  // Auto-focus textarea when loading completes and userId is available
  useEffect(() => {
    if (!uiState.isLoadingThread && userId && textareaRef.current) {
      // Small delay to ensure DOM is ready
      const timeoutId = setTimeout(() => {
        textareaRef.current?.focus()
      }, 100)
      return () => clearTimeout(timeoutId)
    }
  }, [uiState.isLoadingThread, userId])

  // Auto-focus textarea after AI finishes responding
  useEffect(() => {
    // Detect transition from loading (true) to not loading (false)
    const wasLoading = prevIsLoadingRef.current
    const isCurrentlyLoading = uiState.isLoading || uiState.isRegenerating

    // Update the ref for next render
    prevIsLoadingRef.current = isCurrentlyLoading

    // Focus only when transitioning from loading to not loading
    if (wasLoading && !isCurrentlyLoading && userId && textareaRef.current && messages.length > 0) {
      // Small delay to ensure DOM is ready and smooth transition
      const timeoutId = setTimeout(() => {
        textareaRef.current?.focus()
      }, 100)
      return () => clearTimeout(timeoutId)
    }
  }, [uiState.isLoading, uiState.isRegenerating, userId, messages.length])

  // ============================================================================
  // Event Handlers
  // ============================================================================

  // Process a single message (used for both immediate send and queue processing)
  const processMessage = useCallback(async (content: string, files: ImageAttachment[], userMessage: Message) => {
    uiDispatch({ type: 'START_SEND' })
    shouldInterruptRef.current = false
    hasSentMessageRef.current = threadId

    try {
      const assistantMessageId = generateMessageId()
      const isFirstMessage = !messages.some((m) => m.role === "user")
      activeRunRef.current = {
        assistantMessageId,
        firstUserMessage: isFirstMessage ? userMessage.content : undefined,
      }
      const { assistantContent } = await processStream(content, assistantMessageId, files)

      if (onThreadUpdate && assistantContent) {
        const firstUserMsg = messages.find((m) => m.role === "user") || userMessage
        const title = customTitle || truncate(firstUserMsg.content, 60) || "New conversation"
        const messageCount = messages.length + 2
        onThreadUpdate(threadId, title, truncate(assistantContent, 100), undefined, messageCount)
      }
    } catch (error) {
      if (activeRunRef.current?.cancelRequested) {
        const interruptedId = activeRunRef.current.assistantMessageId
        setMessages((previous) => settleInterruptedMessages(previous, interruptedId))
        return
      }
      console.error("Error streaming from LangGraph:", error)
      const errorText = `Error: ${error instanceof Error ? error.message : "Failed to connect to the agent"}`
      const failedId = activeRunRef.current?.assistantMessageId ?? generateMessageId()
      setMessages((prev) => failActiveRun(prev, failedId, errorText))

      if (onThreadUpdate) {
        const messageCount = messages.length + 2
        onThreadUpdate(threadId, customTitle || truncate(userMessage.content, 60) || "New conversation", truncate(errorText, 100), undefined, messageCount)
      }
    } finally {
      activeRunRef.current = null
      uiDispatch({ type: 'FINISH_SEND' })
    }
  }, [threadId, onThreadUpdate, processStream, messages, customTitle, uiDispatch])

  // Process queued messages one by one
  const processQueue = useCallback(async () => {
    if (isProcessingQueueRef.current || activeRunRef.current || messageQueueRef.current.length === 0) return

    isProcessingQueueRef.current = true
    const nextMessage = messageQueueRef.current.shift()!

    // Remove from queue display and add to chat
    setQueuedMessagesDisplay(prev => prev.filter(m => m.id !== nextMessage.userMessage.id))
    setMessages((prev) => [...prev, nextMessage.userMessage])

    try {
      await processMessage(nextMessage.content, nextMessage.files, nextMessage.userMessage)
    } finally {
      isProcessingQueueRef.current = false
    }

    // Process next in queue if any
    if (messageQueueRef.current.length > 0) {
      processQueue()
    }
  }, [processMessage])

  // Queue completion has its own transition ref: focus restoration updates its ref first.
  const previousQueueLoadingRef = useRef(false)
  useEffect(() => {
    const wasLoading = previousQueueLoadingRef.current
    const isCurrentlyLoading = uiState.isLoading || uiState.isRegenerating

    previousQueueLoadingRef.current = isCurrentlyLoading

    // When loading finishes and there are queued messages, process them
    if (wasLoading && !isCurrentlyLoading && messageQueueRef.current.length > 0) {
      processQueue()
    }
  }, [uiState.isLoading, uiState.isRegenerating, processQueue])

  // Auto-send initial message (for ?q= URL param). The claim is synchronous so
  // React StrictMode replay cannot start a second run before SET_AUTO_SENT renders.
  const claimedInitialThreadsRef = useRef(new Set<string>())
  useEffect(() => {
    const trimmedMessage = claimInitialPrompt(
      claimedInitialThreadsRef.current,
      threadId,
      initialMessage,
      !uiState.hasAutoSent && !uiState.isLoadingThread && Boolean(userId && client),
    )
    if (!trimmedMessage) return

    uiDispatch({ type: 'SET_AUTO_SENT', payload: true })
    const cappedMessage = trimmedMessage.slice(0, MAX_INPUT_CHARS)
    if (trimmedMessage.length > MAX_INPUT_CHARS) {
      setInputError(INPUT_TOO_LONG_MESSAGE)
    }

    if (autoSend) {
      const userMessage = createUserMessage(cappedMessage)
      setMessages((prev) => [...prev, userMessage])
      trackEvent("Chat Message Sent", {
        threadId,
        messageCount: messages.length + 1,
        hasAttachments: false,
      })
      processMessage(cappedMessage, [], userMessage)
        .then(() => onInitialMessageSent?.())
        .catch((error) => {
          console.error('Failed to auto-send initial message:', error)
          onInitialMessageSent?.() // Clear URL param even on error to prevent retry loops
        })
    } else {
      // Just populate input (existing behavior for ticket page, etc.)
      setLimitedInput(trimmedMessage)
    }
  }, [initialMessage, autoSend, uiState.hasAutoSent, uiState.isLoadingThread, userId, client, setLimitedInput, uiDispatch, processMessage, onInitialMessageSent, threadId, messages])

  const handleSend = useCallback(async () => {
    if (!uiState.input.trim() && attachedFiles.length === 0) {
      return
    }

    if (!userId || !client) {
      return
    }

    if (limitComposerInput(uiState.input, getAttachedTextLength(attachedFiles), MAX_INPUT_CHARS).overLimit) {
      setInputError(INPUT_TOO_LONG_MESSAGE)
      return
    }

    trackEvent("Chat Message Sent", {
      threadId,
      messageCount: messages.length + messageQueueRef.current.length + 1,
      hasAttachments: attachedFiles.length > 0,
    })

    const userMessage = createUserMessage(uiState.input)
    if (attachedFiles.length > 0) {
      userMessage.images = attachedFiles
    }

    const currentInput = uiState.input
    const currentFiles = [...attachedFiles]

    // Clear input and files immediately
    setInput("")
    inputLengthRef.current = 0
    setInputError(null)
    clearFiles()

    // If currently loading, queue the message (don't show in chat yet)
    if (activeRunRef.current || uiState.isLoading || uiState.isRegenerating) {
      const queuedItem = {
        content: currentInput,
        files: currentFiles,
        userMessage,
      }
      messageQueueRef.current.push(queuedItem)
      setQueuedMessagesDisplay(prev => [...prev, { content: currentInput, id: userMessage.id }])
      return
    }

    // Show message in chat and process immediately
    setMessages((prev) => [...prev, userMessage])
    await processMessage(currentInput, currentFiles, userMessage)

    // Check if anything was queued while processing
    if (messageQueueRef.current.length > 0) {
      processQueue()
    }
  }, [uiState.input, uiState.isLoading, uiState.isRegenerating, attachedFiles, userId, client, setInput, clearFiles, processMessage, processQueue, threadId, messages])

  const removeQueuedMessage = useCallback((id: string) => {
    messageQueueRef.current = messageQueueRef.current.filter(
      (item) => item.userMessage.id !== id
    )
    setQueuedMessagesDisplay((prev) => prev.filter((m) => m.id !== id))
  }, [])

  const handleStop = useCallback(async () => {
    console.log('User requested stop')
    uiDispatch({ type: 'SET_STOPPING', payload: true })
    shouldInterruptRef.current = true
    const activeRun = activeRunRef.current
    if (!activeRun) {
      uiDispatch({ type: "SET_STOPPING", payload: false })
      return
    }

    activeRun.cancelRequested = true

    if (client && activeRun.runId) {
      try {
        await client.runs.cancel(threadId, activeRun.runId)
      } catch (error) {
        console.warn("Unable to cancel LangGraph run:", error)
      }
    }
  }, [client, threadId, uiDispatch])

  // Double texting: move a queued message to the front, then stop the current
  // answer. When the run settles, the queue effect sends it next, on the same
  // thread, so the agent sees the earlier message and the new one together.
  const sendQueuedMessageNow = useCallback(async (id: string) => {
    const index = messageQueueRef.current.findIndex((item) => item.userMessage.id === id)
    if (index < 0) return
    const [item] = messageQueueRef.current.splice(index, 1)
    messageQueueRef.current.unshift(item)
    trackEvent("Queued Message Sent Now", { threadId })
    if (activeRunRef.current) {
      await handleStop()
    } else {
      processQueue()
    }
  }, [handleStop, processQueue, threadId])

  const handleRegenerate = useCallback(async () => {
    if (activeRunRef.current || uiState.isLoading || uiState.isRegenerating) return

    const lastUserMessage = [...messages].reverse().find((m) => m.role === "user")
    if (!lastUserMessage) return

    const messagesUpToLastUser = messages.slice(0, messages.findIndex((m) => m.id === lastUserMessage.id) + 1)
    setMessages(messagesUpToLastUser)
    uiDispatch({ type: 'START_REGENERATE' })
    shouldInterruptRef.current = false

    try {
      const assistantMessageId = generateMessageId()
      activeRunRef.current = { assistantMessageId }
      const { assistantContent } = await processStream(lastUserMessage.content, assistantMessageId, lastUserMessage.images)

      if (onThreadUpdate && assistantContent) {
        const firstUserMsg = messagesUpToLastUser.find((m) => m.role === "user")
        const title = customTitle || (firstUserMsg ? truncate(firstUserMsg.content, 60) : "New conversation")
        const messageCount = messagesUpToLastUser.length + 1
        onThreadUpdate(threadId, title, truncate(assistantContent, 100), undefined, messageCount)
      }
    } catch (error) {
      if (activeRunRef.current?.cancelRequested) {
        const interruptedId = activeRunRef.current.assistantMessageId
        setMessages((previous) => settleInterruptedMessages(previous, interruptedId))
        return
      }
      console.error("Error regenerating:", error)
      const errorText = `Error: ${error instanceof Error ? error.message : "Failed to regenerate response"}`
      const failedId = activeRunRef.current?.assistantMessageId ?? generateMessageId()
      setMessages((prev) => failActiveRun(prev, failedId, errorText))
    } finally {
      activeRunRef.current = null
      uiDispatch({ type: 'FINISH_REGENERATE' })
    }
  }, [uiState.isLoading, uiState.isRegenerating, messages, processStream, onThreadUpdate, threadId, uiDispatch])

  const handleEditAndRerun = useCallback(async (messageId: string, newContent: string) => {
    console.log('Edit and rerun from message:', messageId, 'new content:', newContent.slice(0, 50))

    if (activeRunRef.current || uiState.isLoading || uiState.isRegenerating) return

    const messageIndex = messages.findIndex((m) => m.id === messageId)
    if (messageIndex === -1) return

    const messagesUpToEdit = messages.slice(0, messageIndex)
    const updatedMessage = {
      ...messages[messageIndex],
      content: newContent,
    }

    setMessages([...messagesUpToEdit, updatedMessage])
    uiDispatch({ type: 'SET_LOADING', payload: true })
    shouldInterruptRef.current = false

    try {
      const assistantMessageId = generateMessageId()
      console.log('Rerunning from edited message with assistantMessageId:', assistantMessageId)
      activeRunRef.current = { assistantMessageId }
      const { assistantContent } = await processStream(newContent, assistantMessageId, updatedMessage.images)

      if (onThreadUpdate && assistantContent) {
        const firstUserMsg = messagesUpToEdit.find((m) => m.role === "user") || updatedMessage
        const title = customTitle || truncate(firstUserMsg.content, 60) || "New conversation"
        const messageCount = messagesUpToEdit.length + 2
        onThreadUpdate(threadId, title, truncate(assistantContent, 100), undefined, messageCount)
      }
    } catch (error) {
      if (activeRunRef.current?.cancelRequested) {
        const interruptedId = activeRunRef.current.assistantMessageId
        setMessages((previous) => settleInterruptedMessages(previous, interruptedId))
        return
      }
      console.error("Error rerunning from edit:", error)
      const errorText = `Error: ${error instanceof Error ? error.message : "Failed to rerun from edit"}`
      const failedId = activeRunRef.current?.assistantMessageId ?? generateMessageId()
      setMessages((prev) => failActiveRun(prev, failedId, errorText))
    } finally {
      activeRunRef.current = null
      uiDispatch({ type: 'SET_LOADING', payload: false })
      uiDispatch({ type: 'SET_STOPPING', payload: false })
    }
  }, [uiState.isLoading, uiState.isRegenerating, messages, processStream, onThreadUpdate, threadId, uiDispatch])

  const handleCopy = async (content: string, messageId: string) => {
    await navigator.clipboard.writeText(content)
    uiDispatch({ type: 'SET_COPIED_ID', payload: messageId })
    setTimeout(() => uiDispatch({ type: 'SET_COPIED_ID', payload: null }), 2000)
  }

  const handleFileButtonClick = useCallback((e: React.MouseEvent) => {
    e.preventDefault()
    e.stopPropagation()
    if (fileInputRef.current) {
      fileInputRef.current.click()
    }
  }, [])

  // ============================================================================
  // Computed Values
  // ============================================================================

  // Check if this is a new chat (no messages yet)
  const isNewChat = messages.length === 0 && !uiState.isLoadingThread

  // ============================================================================
  // Render
  // ============================================================================

  return (
    <>
      <main className="relative flex min-h-0 min-w-0 flex-1 flex-col overflow-hidden bg-surface-level-1">
        {uiState.isLoadingThread && <MessageListSkeleton />}
        {!isNewChat && !uiState.isLoadingThread && <MessageList
          key={threadId}
          messages={messages}
          showToolCalls={showToolCalls}
          isRegenerating={uiState.isLoading || uiState.isRegenerating}
          copiedId={uiState.copiedId}
          onCopy={handleCopy}
          onRegenerate={handleRegenerate}
          onEditAndRerun={handleEditAndRerun}
          feedbackComment={feedbackComment}
          showCommentInput={showCommentInput}
          onFeedback={handleFeedback}
          onSubmitComment={handleSubmitComment}
          onCancelComment={handleCancelComment}
          onToggleComment={handleToggleComment}
          setFeedbackComment={setFeedbackComment}
        />}

        {isNewChat ? (
          <WelcomeScreen
            input={cappedDisplayInput}
            onInputChange={setLimitedInput}
            onSend={handleSend}
            isLoading={uiState.isLoading || uiState.isRegenerating}
            isStopping={uiState.isStopping}
            onStop={handleStop}
            userId={userId}
            attachedFiles={attachedFiles}
            uploadError={uploadError}
            inputError={inputError}
            isDragging={isDragging}
            onDragOver={handleDragOver}
            onDragLeave={handleDragLeave}
            onDrop={handleDrop}
            onPaste={handlePaste}
            onRemoveFile={removeFile}
            onFileButtonClick={handleFileButtonClick}
            fileInputRef={fileInputRef}
            onFileSelect={handleFileSelect}
            textareaRef={textareaRef}
            isVoiceListening={isVoiceListening}
            isVoiceSupported={isVoiceSupported}
            onVoiceToggle={toggleVoiceListening}
            voiceError={voiceError}
          />
        ) : (
          <ChatInput
            input={cappedDisplayInput}
            onInputChange={setLimitedInput}
            onSend={handleSend}
            isLoading={uiState.isLoading || uiState.isRegenerating}
            isStopping={uiState.isStopping}
            onStop={handleStop}
            userId={userId}
            attachedFiles={attachedFiles}
            uploadError={uploadError}
            inputError={inputError}
            isDragging={isDragging}
            onDragOver={handleDragOver}
            onDragLeave={handleDragLeave}
            onDrop={handleDrop}
            onPaste={handlePaste}
            onRemoveFile={removeFile}
            onFileButtonClick={handleFileButtonClick}
            fileInputRef={fileInputRef}
            onFileSelect={handleFileSelect}
            textareaRef={textareaRef}
            isVoiceListening={isVoiceListening}
            isVoiceSupported={isVoiceSupported}
            onVoiceToggle={toggleVoiceListening}
            voiceError={voiceError}
            queuedMessages={queuedMessagesDisplay}
            onRemoveQueuedMessage={removeQueuedMessage}
            onSendQueuedMessageNow={sendQueuedMessageNow}
          />
        )}
        <Text
          as="p"
          variant="xs"
          color="tertiary"
          className="shrink-0 px-4 pb-3 pt-1 text-center"
        >
          {AI_DISCLAIMER}
        </Text>
      </main>
    </>
  )
}
