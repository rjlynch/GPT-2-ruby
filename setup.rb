require 'httparty'
require 'debug'
require 'fileutils'

weights_dir = ENV.fetch("WEIGHTS_DIR", "weights")
data_dir = ENV.fetch("DATA_DIR", "data")

required = [
  # [
  #   "weights/gpt2-small-124M.safetensors",
  #   "https://huggingface.co/rasbt/gpt2-from-scratch-pytorch/resolve/main/gpt2-small-124M.safetensors"
  # ],
  [
    File.join(weights_dir, "gpt2-medium-355M.safetensors"),
    "https://huggingface.co/rasbt/gpt2-from-scratch-pytorch/resolve/main/gpt2-medium-355M.safetensors"
  ],
  [
    File.join(data_dir, "instructions-data.json"),
    "https://raw.githubusercontent.com/rasbt/LLMs-from-scratch/main/ch07/01_main-chapter-code/instruction-data.json"
  ]
]


required.each do |path, source|
  unless File.exist?(path)
    FileUtils.mkdir_p(File.dirname(path))
    response = HTTParty.get(source)

    if response.success?
      File.write(path, response.body)
    else
      raise "HTTP ERROR: #{response.code}\n#{response.body}"
    end
  end
end
