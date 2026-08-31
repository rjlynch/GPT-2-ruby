class InstructionDataset < Torch::Utils::Data::Dataset
  def initialize(data, tokenizer)
    @data = data
    @encoded_texts = []

    data.each do |entry|
      instruction_plus_input = InstructHelpers.format_input(entry)
      response_text = "\n\n### Response:\n#{entry['output']}"
      full_text = instruction_plus_input + response_text
      @encoded_texts << tokenizer.encode(full_text).ids
    end

    def [](index)
      @encoded_texts[index]
    end

    def length
      @data.length
    end

    def size
      length
    end
  end
end
