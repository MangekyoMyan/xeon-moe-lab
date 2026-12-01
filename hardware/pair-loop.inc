// Inside llama_context::decode, before the ordinary per-ubatch output handling.
        if (!lab_control.dir.empty() && lab_control.mode!="A" && ubatch.n_tokens==128 &&
            ubatch.pos[0]==lab_control.first && n_tokens_all-n_tokens_prev>=256 &&
            model.arch==LLM_ARCH_DEEPSEEK41 && cparams.causal_attn &&
            !has_samplers && !cparams.embeddings && !cparams.embeddings_nextn &&
            !cparams.pipeline_parallel && !moe_cache && cparams.n_seq_max==1 &&
            cparams.n_ubatch==128 && !ubatch.embd && !ubatch.is_mixed() &&
            std::none_of(cparams.embeddings_layer_inp.begin(),cparams.embeddings_layer_inp.end(),[](bool b){return b;})) {
            try {
                const auto start=pair7::ns();
                const auto limit=gf_res_reserve->get_max_nodes();
                auto * owner=dynamic_cast<pair_meta::Reserve *>(gf_res_reserve.get());
                pair7::require(owner!=nullptr,"private metadata owner");
                pair_meta::Lease lease(owner->bank,lab_control.retain,limit,lab_control.first,lab_control.meta_log,lab_control.measure_meta);
                pair7::Group first(limit,lease,0),second(limit,lease,1);
                pair7::Trial trial(lab_control,first,second);
                pair_meta::Result combined(limit*2,lease,2);
                lease.begin(pair_meta::sync_in);
                ggml_backend_sched_synchronize(sched.get());
                lease.finish(pair_meta::sync_in);
                lease.begin(pair_meta::reset_in);
                ggml_backend_sched_reset(sched.get());
                lease.finish(pair_meta::reset_in);
                gf_res_prev_active=nullptr;
                struct Reset {
                    ggml_backend_sched_t s;
                    pair_meta::Lease & lease;
                    ~Reset(){
                        lease.begin(pair_meta::sync_out);
                        ggml_backend_sched_synchronize(s);
                        lease.finish(pair_meta::sync_out);
                        lease.begin(pair_meta::reset_out);
                        ggml_backend_sched_reset(s);
                        pair7::active=nullptr;
                        lease.finish(pair_meta::reset_out);
                        lease.begin(pair_meta::destroy_return);
                    }
                } reset{sched.get(),lease};
                pair7::require(hparams.n_layer()==40 && hparams.n_swa==128 && hparams.dsv41_cand_src==20 &&
                    hparams.dsv41_kv_src[7]==2 && hparams.dsv41_topk_src[7]==2 &&
                    hparams.dsv41_kv_src[8]==8 && hparams.dsv41_topk_src[8]==8,"model ownership at cut");
                for (int g=0;g<2;g++) {
                    if (g) pair7::require(mctx->next(),"missing second microbatch");
                    const auto & u=mctx->get_ubatch();
                    auto & group=*trial.groups[g];
                    pair7::require(u.token&&!u.embd&&!u.is_mixed()&&u.n_tokens==128&&u.n_seqs_unq==1&&u.n_pos==1,"unsupported microbatch");
                    for(int i=0;i<128;++i) {
                        pair7::require(u.pos[i]==lab_control.first+128*g+i && u.n_seq_id[i]==1 && u.seq_id[i][0]==0,
                                      "non-contiguous sequence");
                        group.outputs+=!!u.output[i];
                    }
                    n_outputs=group.outputs;
                    pair7::require(mctx->apply(),"memory plan apply");
                    auto params=graph_params(&group.result,u,mctx.get(),ctx_type_to_graph_type(cparams.ctx_type));
                    pair7::require(model.build_graph(params)==group.result.get_gf(),"build original 128 graph");
                    group.prepare(backend_cpu,u,lab_control.diagnostic);
                }
                trial.build(combined);
                auto * graph=combined.get_gf();
                const auto prepared=pair7::ns();
                pair7::require(ggml_backend_sched_alloc_graph(sched.get(),graph),"pair workspace allocation");
                for(auto * v:trial.groups) for (auto * op:v->projection) {
                    pair7::require(op->src[2]==v->ids,"route would need a later backend copy");
                    pair7::require(ggml_backend_sched_get_tensor_backend(sched.get(),op)==
                        ggml_backend_sched_get_tensor_backend(sched.get(),v->ids) &&
                        std::string(ggml_backend_name(ggml_backend_sched_get_tensor_backend(sched.get(),op)))=="CUDA0","route device");
                }
                const auto allocated=pair7::ns();
                pair7::active=&trial;
                pair7::require(graph_compute(graph,true)==GGML_STATUS_SUCCESS,"pair execution");
                ggml_backend_sched_synchronize(sched.get());
                const auto done=pair7::ns();
                lease.begin(pair_meta::output_read);
                pair7::require(trial.invoked==std::array<int,3>{1,1,1},"layer 7 projection was bypassed");
                for(int g=0;g<2;g++) {
                    auto & v=*trial.groups[g];
                    if(v.outputs) {
                        auto * t=v.result.get_logits();
                        pair7::require(t && logits.data && n_outputs_prev+v.outputs<=n_outputs_all &&
                            t->ne[0]==n_vocab && t->ne[1]==v.outputs && t->type==GGML_TYPE_F32,"output rows");
                        ggml_backend_tensor_get(t,logits.data+n_outputs_prev*n_vocab,0,v.outputs*n_vocab*sizeof(float));
                    }
                    if(lab_control.diagnostic) {
                        std::vector<char> out(ggml_nbytes(v.joined));
                        ggml_backend_tensor_get(v.joined,out.data(),0,out.size());
                        auto stem=lab_control.dir/("layer7-"+std::to_string(lab_control.first+128*g));
                        pair7::binary(stem.string()+".f32",out.data(),out.size());
                        pair7::binary(stem.string()+".ids",trial.ordered[g].data(),trial.ordered[g].size()*sizeof(int32_t));
                    }
                    n_outputs_prev+=v.outputs;
                }
                lease.finish(pair_meta::output_read);
                n_tokens_prev+=256;
                std::ostringstream receipt;
                receipt << "complete " << lab_control.mode << " " << lab_control.first << " " << start << " " << prepared << " "
                        << allocated << " " << trial.first_upload << " " << done << " " << first.input_bytes << " " << second.input_bytes;
                const auto gpu=ggml_backend_sched_get_tensor_backend(sched.get(),first.projection[0]);
                receipt<<" "<<ggml_backend_sched_get_buffer_size(sched.get(),gpu)<<" "<<ggml_backend_sched_get_buffer_size(sched.get(),backend_cpu);
                for(int p=0;p<3;p++) {
                    auto * t=first.projection[p]->src[0];
                    receipt<<" "<<trial.calls[p]<<" "<<trial.copied[p]<<" "
                           <<(trial.stages[p]-reinterpret_cast<uintptr_t>(ggml_backend_buffer_get_base(t->buffer)));
                }
                lease.receipt(receipt,model.n_tensors());
                pair7::record(lab_control.dir,receipt.str());
                lease.complete=true;
                continue;
            } catch (...) {
                return pair_failure::discard(
                    [&] { memory->clear(true); },
                    [&] { pair_failure::report_current_exception(lab_control.dir); });
            }
        }
