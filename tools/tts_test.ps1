Add-Type -AssemblyName System.Speech
$out = "C:\Titulky_mobil\test_en.wav"
$fmt = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo(16000, [System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen, [System.Speech.AudioFormat.AudioChannel]::Mono)
$s = New-Object System.Speech.Synthesis.SpeechSynthesizer
$s.SetOutput($out, $fmt)
$s.Speak("Hello, how are you today?")
Start-Sleep -Milliseconds 1500
$s.Speak("The weather is nice and I like live subtitles on my phone.")
Start-Sleep -Milliseconds 1500
$s.Speak("This is a test of English to Czech live translation.")
Start-Sleep -Milliseconds 800
$s.Speak("Goodbye, see you soon.")
$s.Dispose()
Write-Host "HOTNO: $out"