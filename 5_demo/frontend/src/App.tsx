import { lazy, Suspense, useEffect, useRef, useState } from "react"
import {
  ArrowRight, Braces, Check, CircleAlert, Clipboard, Cpu, Download, FileScan,
  FileText, Layers3, LoaderCircle, LockKeyhole, ScanLine, Upload, X,
} from "lucide-react"

import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { Card } from "@/components/ui/card"
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select"
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs"
import "./demo.css"

const PdfPreview = lazy(() => import("./PdfPreview").then(({ PdfPreview }) => ({ default: PdfPreview })))

type Model = "paddle" | "glm"
type ModelStatus = { id: Model; label: string; ready: boolean }
type Status = { cuda: boolean; models: ModelStatus[]; max_bytes: number; max_pages: number }
type Row = Record<string, string | null>
type Prediction = {
  full_name: string | null
  email: string | null
  phone: string | null
  address: string | null
  professional_summary: string | null
  skills: string[]
  projects: string[]
  certifications: string[]
  languages: string[]
  education: Row[]
  experience: Row[]
}
type Result = {
  model: Model
  precision: "FP16"
  pages: number
  seconds: number
  schema_valid: boolean
  route: string
  prediction: Prediction
}

const models: Record<Model, string> = { paddle: "PaddleOCR-VL 1.5", glm: "GLM-OCR" }
const groupNames = ["Thông tin chung", "Kỹ năng & hoạt động", "Học vấn & kinh nghiệm"]

async function json<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(path, init)
  const body = await response.json().catch(() => null)
  if (!response.ok) throw new Error(body?.error || "Không kết nối được với pipeline.")
  if (!body) throw new Error("Pipeline không trả về JSON.")
  return body as T
}

function SectionHeading({ icon: Icon, title, detail }: {
  icon: typeof FileText; title: string; detail: string
}) {
  return (
    <div className="flex min-w-0 items-center gap-3">
      <span className="grid size-10 shrink-0 place-items-center rounded-xl border border-border bg-muted/60">
        <Icon className="size-[18px] text-foreground/75" aria-hidden="true" />
      </span>
      <div className="min-w-0">
        <h2 className="text-[15px] font-semibold tracking-tight">{title}</h2>
        <p className="mt-0.5 text-xs leading-relaxed text-muted-foreground">{detail}</p>
      </div>
    </div>
  )
}

function TextValue({ value }: { value: string | null }) {
  return value ? <span className="wrap-anywhere leading-6">{value}</span> : <span className="text-muted-foreground">—</span>
}

function ResultFields({ prediction: p }: { prediction: Prediction }) {
  const general = [
    ["Họ và tên", p.full_name], ["Email", p.email], ["Điện thoại", p.phone], ["Địa chỉ", p.address],
    ["Tóm tắt", p.professional_summary],
  ] as const
  const grouped = [
    ["Kỹ năng", p.skills], ["Dự án", p.projects], ["Chứng chỉ", p.certifications], ["Ngoại ngữ", p.languages],
  ] as const
  const records = [
    ["Học vấn", p.education, "school", { degree: "Bằng cấp", major: "Ngành", start_date: "Bắt đầu", end_date: "Kết thúc" }],
    ["Kinh nghiệm", p.experience, "title", { company: "Công ty", start_date: "Bắt đầu", end_date: "Kết thúc", description: "Mô tả" }],
  ] as const
  return (
    <div className="space-y-6 px-5 pb-6 pt-1 sm:px-6">
      <section>
        <h3 className="group-heading">Thông tin chung</h3>
        <dl className="divide-y divide-border">
          {general.map(([label, value]) => (
            <div className="grid gap-1 py-2.5 text-sm sm:grid-cols-[112px_1fr] sm:gap-3" key={label}>
              <dt className="pt-0.5 text-xs font-medium text-muted-foreground">{label}</dt>
              <dd className="min-w-0"><TextValue value={value} /></dd>
            </div>
          ))}
        </dl>
      </section>
      <section>
        <h3 className="group-heading">Kỹ năng & hoạt động</h3>
        <dl className="divide-y divide-border">
          {grouped.map(([label, values]) => (
            <div className="grid gap-1 py-2.5 text-sm sm:grid-cols-[112px_1fr] sm:gap-3" key={label}>
              <dt className="pt-1 text-xs font-medium text-muted-foreground">{label}</dt>
              <dd className="flex min-w-0 flex-wrap gap-1.5">
                {values.length ? values.map((value, i) => <Badge variant="secondary" key={value + i} className="h-auto max-w-full wrap-anywhere whitespace-normal">{value}</Badge>) : <TextValue value={null} />}
              </dd>
            </div>
          ))}
        </dl>
      </section>
      <section>
        <h3 className="group-heading">Học vấn & kinh nghiệm</h3>
        <div className="space-y-4 pt-3">
          {records.map(([label, values, titleKey, keys]) => (
            <div key={label}>
              <h4 className="mb-2 text-xs font-medium text-muted-foreground">{label}</h4>
              <div className="space-y-2">
                {values.length ? values.map((row, i) => (
                  <article className="min-w-0 space-y-1 rounded-xl border border-border bg-muted/35 px-3.5 py-3 text-sm" key={i}>
                    <h5 className="font-semibold"><TextValue value={row[titleKey]} /></h5>
                    {Object.entries(keys).map(([key, keyLabel]) => row[key] && (
                      <p key={key}><span className="mr-2 text-xs text-muted-foreground">{keyLabel}</span><TextValue value={row[key]} /></p>
                    ))}
                  </article>
                )) : <TextValue value={null} />}
              </div>
            </div>
          ))}
        </div>
      </section>
    </div>
  )
}

export function App() {
  const input = useRef<HTMLInputElement>(null)
  const [status, setStatus] = useState<Status | null>(null)
  const [offline, setOffline] = useState(false)
  const [model, setModel] = useState<Model>("paddle")
  const [file, setFile] = useState<File | null>(null)
  const [revision, setRevision] = useState(0)
  const [dragging, setDragging] = useState(false)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState("")
  const [result, setResult] = useState<Result | null>(null)
  const [copied, setCopied] = useState(false)

  useEffect(() => {
    const signal = new AbortController()
    void json<Status>("/api/status", signal).then(setStatus).catch(() => {
      if (!signal.signal.aborted) setOffline(true)
    })
    return () => signal.abort()
  }, [])

  const maxBytes = status?.max_bytes ?? 12 * 1024 * 1024
  const available = Boolean(status?.cuda && status.models.find(({ id }) => id === model)?.ready)
  const resultJson = result ? JSON.stringify(result.prediction, null, 2) : ""

  function choose(selected?: File) {
    if (!selected) return
    setError("")
    if (!selected.name.toLowerCase().endsWith(".pdf")) {
      setError("Hãy chọn tệp có định dạng PDF.")
      return
    }
    if (!selected.size || selected.size > maxBytes) {
      setError("Tệp PDF phải có nội dung và dung lượng tối đa 12 MB.")
      return
    }
    setFile(selected)
    setRevision((previous) => previous + 1)
    setResult(null)
    setCopied(false)
  }

  async function run() {
    if (!file || busy || !available) return
    setBusy(true)
    setError("")
    setResult(null)
    setCopied(false)
    try {
      setResult(await json<Result>("/api/parse?model=" + model, {
        method: "POST", headers: { "Content-Type": "application/pdf" }, body: file,
      }))
    } catch (error) {
      setError(error instanceof Error ? error.message : "Không xử lý được CV này.")
    } finally {
      setBusy(false)
    }
  }

  function download() {
    if (!file || !result) return
    const link = document.createElement("a")
    link.href = URL.createObjectURL(new Blob([resultJson + "\n"], { type: "application/json" }))
    link.download = file.name.replace(/\.pdf$/i, "") + "-" + result.model + ".json"
    link.click()
    window.setTimeout(() => URL.revokeObjectURL(link.href), 1000)
  }

  async function copy() {
    try {
      await navigator.clipboard.writeText(resultJson)
      setCopied(true)
    } catch {
      setError("Không thể sao chép. Bạn vẫn có thể tải JSON.")
    }
  }

  return (
    <div className="min-h-svh">
      <header className="border-b border-border bg-background">
        <div className="mx-auto flex min-h-17 max-w-[1380px] items-center justify-between gap-3 px-5 sm:px-9">
          <div className="flex items-center gap-2.5">
            <span className="grid size-9 place-items-center rounded-[11px] bg-primary text-primary-foreground"><ScanLine className="size-[19px]" /></span>
            <span className="text-base font-semibold tracking-tight">CV Parser</span>
            <span className="mx-1 hidden h-4 w-px bg-border sm:block" aria-hidden="true" />
            <span className="hidden font-mono text-xs text-muted-foreground sm:block">IT4772</span>
          </div>
          <Badge variant="outline" className="h-7 gap-2 border-border bg-background px-2.5 font-medium text-muted-foreground">
            <span className={"size-2 rounded-full " + (status?.cuda ? "bg-emerald-600" : "bg-neutral-400")} aria-hidden="true" />
            {status?.cuda ? "GPU sẵn sàng" : offline ? "Máy chủ ngoại tuyến" : status ? "Chưa có GPU" : "Đang kết nối"}
          </Badge>
        </div>
      </header>

      <main className="mx-auto max-w-[1380px] px-5 pb-12 pt-9 sm:px-9 sm:pt-12">
        <div className="mb-7">
          <h1 className="text-[38px] font-semibold leading-[1.08] tracking-[-.055em] sm:text-[49px]">Trích xuất CV</h1>
          <p className="mt-3 text-sm leading-6 text-muted-foreground sm:text-base">Trích xuất 11 trường từ CV IT tiếng Anh bằng mô hình cục bộ.</p>
        </div>

        <div className="grid min-w-0 items-start gap-5 lg:grid-cols-[minmax(0,1fr)_minmax(0,1.12fr)] lg:gap-6">
          <Card className="gap-0 overflow-hidden py-0">
            <div className="border-b border-border px-5 py-4 sm:px-6">
              <SectionHeading icon={FileText} title="Tài liệu đầu vào" detail="Chọn tệp PDF từ máy." />
            </div>
            <div className="space-y-5 p-5 sm:p-6">
              <input
                ref={input} type="file" accept=".pdf,application/pdf" className="hidden" disabled={busy}
                onChange={(event) => { choose(event.target.files?.[0]); event.target.value = "" }}
              />
              {file ? (
                <div className="overflow-hidden rounded-xl border border-border bg-muted/70">
                  <div className="flex items-center gap-3 bg-background px-3.5 py-2.5">
                    <FileText className="size-4 shrink-0 text-muted-foreground" />
                    <div className="min-w-0 flex-1">
                      <p className="truncate text-sm font-medium" title={file.name}>{file.name}</p>
                      <p className="mt-0.5 text-xs text-muted-foreground">{new Intl.NumberFormat("vi-VN", { maximumFractionDigits: 1 }).format(file.size / 1024)} KB</p>
                    </div>
                    <Button variant="ghost" size="icon-sm" disabled={busy} onClick={() => { setFile(null); setResult(null); setError("") }} aria-label="Bỏ PDF"><X /></Button>
                  </div>
                </div>
              ) : (
                <button
                  type="button" disabled={busy} onClick={() => input.current?.click()}
                  onDragOver={(event) => { event.preventDefault(); if (!busy) setDragging(true) }}
                  onDragLeave={() => setDragging(false)}
                  onDrop={(event) => { event.preventDefault(); setDragging(false); if (!busy) choose(event.dataTransfer.files[0]) }}
                  className={"drop-zone group flex min-h-49 w-full flex-col items-center justify-center rounded-xl border border-dashed px-5 py-7 text-center transition-colors disabled:cursor-wait " +
                    (dragging ? "border-foreground/65 bg-muted" : "border-foreground/20 bg-muted/30 hover:border-foreground/45 hover:bg-muted/70")}
                >
                  <span className="grid size-11 place-items-center rounded-xl border border-border bg-background shadow-sm"><Upload className="size-[19px]" /></span>
                  <span className="mt-3 text-sm font-semibold">Tải lên hoặc kéo thả PDF</span>
                  <span className="mt-1.5 text-xs text-muted-foreground">Tối đa 12 MB · {status?.max_pages ?? 3} trang</span>
                </button>
              )}

              {file && (
                <Button variant="outline" disabled={busy} onClick={() => input.current?.click()}><Upload /> Đổi tệp</Button>
              )}
            </div>
            <div className="space-y-3 border-t border-border bg-muted/25 px-5 py-4 sm:px-6">
              <label className="block text-xs font-semibold" htmlFor="model">Mô hình FP16</label>
              <div className="grid gap-2 sm:grid-cols-[minmax(0,1fr)_auto]">
                <Select value={model} disabled={busy} onValueChange={(value: Model) => { setModel(value); setResult(null); setCopied(false); setError("") }}>
                  <SelectTrigger id="model" className="w-full border-border bg-background data-[size=default]:h-10 **:data-[slot=select-value]:mr-auto"><Cpu className="size-4 text-muted-foreground" /><SelectValue /></SelectTrigger>
                  <SelectContent>{Object.entries(models).map(([id, label]) => (
                    <SelectItem key={id} value={id}>{label}</SelectItem>
                  ))}</SelectContent>
                </Select>
                <Button disabled={busy || !file || !available} onClick={() => void run()} className="h-10 justify-center px-5">
                  {busy ? <LoaderCircle className="animate-spin" /> : <ArrowRight />}
                  {busy ? "Đang trích xuất" : "Trích xuất"}
                </Button>
              </div>
              <p className="flex items-center gap-1.5 text-xs leading-5 text-muted-foreground">
                <LockKeyhole className="size-3.5 shrink-0" /> PDF được xử lý trên máy này.
              </p>
              {status?.cuda && !available && <p className="text-xs text-destructive">Thiếu trọng số cho mô hình đã chọn.</p>}
              {offline && <p className="text-xs text-destructive">Hãy mở máy chủ demo cục bộ và tải lại trang.</p>}
            </div>
            {file && (
              <div className="border-t border-border bg-muted/70">
                <Suspense fallback={<div className="grid min-h-68 place-items-center"><LoaderCircle className="size-5 animate-spin text-muted-foreground" aria-label="Đang mở PDF" /></div>}>
                  <PdfPreview key={revision} file={file} />
                </Suspense>
              </div>
            )}
          </Card>

          <Card className="min-w-0 gap-0 overflow-hidden py-0" aria-busy={busy}>
            <div className="flex flex-wrap items-center justify-between gap-x-3 gap-y-2 border-b border-border px-5 py-4 sm:px-6">
              <SectionHeading icon={Layers3} title="Kết quả trích xuất" detail={result ? models[result.model] + " · FP16" : "Xem các trường thông tin và JSON."} />
              <Button variant="outline" size="sm" disabled={!result} onClick={download} className="shrink-0"><Download /> Tải JSON</Button>
            </div>
            {error && <div role="alert" className="mx-5 mt-4 flex gap-2 rounded-xl border border-destructive/25 bg-destructive/5 px-3 py-2.5 text-sm text-destructive sm:mx-6"><CircleAlert className="mt-0.5 size-4 shrink-0" />{error}</div>}
            {busy ? (
              <div className="grid min-h-[430px] place-items-center px-5 text-center" role="status">
                <div>
                  <LoaderCircle className="mx-auto mb-4 size-8 animate-spin text-muted-foreground" />
                  <h3 className="text-base font-semibold">Đang phân tích CV</h3>
                  <p className="mt-1.5 max-w-67 text-sm leading-6 text-muted-foreground">Pipeline đang chạy trên GPU. Lần đầu có thể lâu hơn do nạp mô hình.</p>
                </div>
              </div>
            ) : result ? (
              <div aria-live="polite">
                <div className="flex flex-wrap items-center gap-x-3 gap-y-2 px-5 pt-4 text-xs text-muted-foreground sm:px-6">
                  <Badge variant="secondary" className="gap-1.5"><Check className="size-3" /> Đúng lược đồ</Badge>
                  <span>{result.pages} trang</span>
                  <span>{new Intl.NumberFormat("vi-VN").format(result.seconds)} giây</span>
                  <span>{result.route === "direct_fallback" ? "Sinh trực tiếp dự phòng" : "OCR + LoRA"}</span>
                </div>
                <Tabs defaultValue="fields">
                  <TabsList className="mx-5 my-3 sm:mx-6">
                    <TabsTrigger value="fields">Các trường</TabsTrigger>
                    <TabsTrigger value="json"><Braces /> JSON</TabsTrigger>
                  </TabsList>
                  <TabsContent value="fields"><ResultFields prediction={result.prediction} /></TabsContent>
                  <TabsContent value="json" className="px-5 pb-6 sm:px-6">
                    <div className="overflow-hidden rounded-xl border border-border bg-muted/55">
                      <div className="flex items-center justify-between border-b border-border px-3 py-2">
                        <span className="font-mono text-xs text-muted-foreground">result.json</span>
                        <Button variant="ghost" size="sm" onClick={() => void copy()}>{copied ? <Check /> : <Clipboard />}{copied ? "Đã sao chép" : "Sao chép"}</Button>
                      </div>
                      <pre className="max-h-[580px] overflow-auto px-3 py-4 font-mono text-xs leading-6">{resultJson}</pre>
                    </div>
                  </TabsContent>
                </Tabs>
              </div>
            ) : (
              <div className="min-h-[430px] px-5 pb-7 sm:px-6">
                <div className="flex min-h-57 flex-col items-center justify-center text-center">
                  <span className="grid size-13 place-items-center rounded-2xl border border-border bg-muted/70"><FileScan className="size-[23px] text-muted-foreground" /></span>
                  <h3 className="mt-4 text-[15px] font-semibold">{file ? "Sẵn sàng trích xuất" : "Chưa có kết quả"}</h3>
                  <p className="mt-1.5 max-w-66 text-sm leading-6 text-muted-foreground">
                    {file ? "Nhấn Trích xuất để chạy mô hình đã chọn." : "Tải PDF để bắt đầu."}
                  </p>
                </div>
                <div className="divide-y divide-border rounded-xl border border-border bg-muted/25 px-3.5">
                  {groupNames.map((label, i) => (
                    <div key={label} className="flex items-center justify-between py-2.5 text-xs text-muted-foreground">
                      <span>{label}</span>
                      <span>{[5, 4, 2][i]} trường</span>
                    </div>
                  ))}
                </div>
              </div>
            )}
          </Card>
        </div>
      </main>
    </div>
  )
}

export default App
