import { useEffect, useRef, useState } from "react"
import { ChevronLeft, ChevronRight, LoaderCircle } from "lucide-react"
import { getDocument, GlobalWorkerOptions, type PDFDocumentProxy } from "pdfjs-dist"
import workerUrl from "pdfjs-dist/build/pdf.worker.min.mjs?url"

import { Button } from "@/components/ui/button"

GlobalWorkerOptions.workerSrc = workerUrl

function Page({ document, number }: { document: PDFDocumentProxy; number: number }) {
  const canvas = useRef<HTMLCanvasElement>(null)
  const [state, setState] = useState<"loading" | "ready" | "error">("loading")

  useEffect(() => {
    let active = true
    let cancel: (() => void) | undefined
    document.getPage(number).then((page) => {
      if (!active || !canvas.current) return
      const viewport = page.getViewport({ scale: Math.min(2, 1100 / page.getViewport({ scale: 1 }).width) })
      canvas.current.width = Math.ceil(viewport.width)
      canvas.current.height = Math.ceil(viewport.height)
      const task = page.render({ canvas: canvas.current, viewport })
      cancel = () => task.cancel()
      return task.promise.then(() => {
        if (active) setState("ready")
      })
    }).catch(() => {
      if (active) setState("error")
    })
    return () => {
      active = false
      cancel?.()
    }
  }, [document, number])

  return (
    <div className="flex min-h-68 items-center justify-center px-5 py-6">
      {state === "loading" && <LoaderCircle className="size-5 animate-spin text-muted-foreground" aria-label="Đang tải trang" />}
      {state === "error" && <p className="text-sm text-muted-foreground">Không thể xem trước trang này.</p>}
      <canvas
        ref={canvas}
        aria-label={"Trang " + number + " của PDF"}
        className={state === "ready" ? "h-auto w-full max-w-[390px] border border-border bg-white shadow-md" : "hidden"}
      />
    </div>
  )
}

export function PdfPreview({ file }: { file: File }) {
  const [document, setDocument] = useState<PDFDocumentProxy | null>(null)
  const [page, setPage] = useState(1)
  const [error, setError] = useState(false)

  useEffect(() => {
    let active = true
    let task: ReturnType<typeof getDocument> | undefined
    file.arrayBuffer().then((buffer) => {
      if (!active) return
      task = getDocument({ data: buffer, stopAtErrors: true })
      return task.promise.then((pdf) => {
        if (active) setDocument(pdf)
      })
    }).catch(() => {
      if (active) setError(true)
    })
    return () => {
      active = false
      if (task) void task.destroy().catch(() => {})
    }
  }, [file])

  if (error) return <p className="px-5 py-12 text-center text-sm text-muted-foreground">Không đọc được bản xem trước PDF.</p>
  if (!document) return <div className="grid min-h-68 place-items-center"><LoaderCircle className="size-5 animate-spin text-muted-foreground" aria-label="Đang mở PDF" /></div>

  return (
    <div>
      <div className="flex items-center justify-center gap-3 border-b border-border bg-background/70 px-3 py-2">
        <Button variant="ghost" size="icon-sm" disabled={page === 1} onClick={() => setPage(page - 1)} aria-label="Trang trước"><ChevronLeft /></Button>
        <span className="text-xs tabular-nums text-muted-foreground">Trang {page} / {document.numPages}</span>
        <Button variant="ghost" size="icon-sm" disabled={page === document.numPages} onClick={() => setPage(page + 1)} aria-label="Trang sau"><ChevronRight /></Button>
      </div>
      <Page key={page} document={document} number={page} />
    </div>
  )
}
