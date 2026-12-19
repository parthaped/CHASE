# Speaks every phrase in phrases.json with the synthetic voices Windows has installed and writes each as a
# 16 kHz, 16 bit, one-channel WAV file into synthetic\<voice>\<id>.wav. Nothing is downloaded.
#
#     powershell -File perception\phrases\make_synthetic.ps1
#
# These are synthetic voices in silence: easier than a person across a room. A score on them is the best case.
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
Add-Type -AssemblyName System.Speech
$phrases = (Get-Content -Raw -Encoding UTF8 (Join-Path $here "phrases.json") | ConvertFrom-Json).phrases
$format = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo(16000, [System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen, [System.Speech.AudioFormat.AudioChannel]::Mono)
$synth = New-Object System.Speech.Synthesis.SpeechSynthesizer
foreach ($voice in $synth.GetInstalledVoices()) {
    $name = $voice.VoiceInfo.Name
    $short = ($name -replace "Microsoft ", "" -replace " Desktop", "").ToLower()
    $dir = Join-Path $here (Join-Path "synthetic" $short)
    New-Item -ItemType Directory -Force $dir | Out-Null
    $synth.SelectVoice($name)
    foreach ($p in $phrases) {
        $synth.SetOutputToWaveFile((Join-Path $dir ($p.id + ".wav")), $format)
        $synth.Speak($p.text)
    }
    $synth.SetOutputToNull()
    Write-Output "$name : $($phrases.Count) phrases in $dir"
}
$synth.Dispose()
