function summary=RQ4_Ns_ActiveLearning(mode,outputDir,archiveFile)
% Paired retained-sample sensitivity over the full interaction (Table H.5).
arguments
    mode (1,:) char {mustBeMember(mode,{'full','archive','smoke'})} = 'full'
    outputDir (1,:) char = ''
    archiveFile (1,:) char = ''
end
sourceDir=fileparts(mfilename('fullpath'));
if isempty(outputDir), outputDir=fullfile(sourceDir,'results','NsActiveLearning',mode); end
if ~isfolder(outputDir), mkdir(outputDir); end
[~,attributes]=fileattrib(outputDir);
outputDir=attributes.Name;
if strcmp(mode,'archive')
    assert(isfile(archiveFile),'RQ4:Archive','Pass a local paired_results.mat file as the third argument.');
    saved=load(archiveFile,'raw','protocol');
    writetable(saved.raw,fullfile(outputDir,'paired_results.csv'));
    summary=writeSummary(saved.raw,saved.protocol,outputDir);
elseif strcmp(mode,'full')
    assert(exist('har_chord_mex','file')==3,'RQ4:MissingMex','Compile the C/MEX sampler first.');
    workers=16;
    pool=gcp('nocreate');
    if isempty(pool)
        cluster=parcluster('local');
        cluster.NumWorkers=max(cluster.NumWorkers,workers);
        jobDir=fullfile(outputDir,'parallel');
        if ~isfolder(jobDir), mkdir(jobDir); end
        cluster.JobStorageLocation=jobDir;
        pool=parpool(cluster,workers);
        cleanup=onCleanup(@()delete(pool));
    end
    assert(~isa(pool,'parallel.ThreadPool') && pool.NumWorkers==workers, ...
        'RQ4:Workers','The full experiment requires 16 process workers.');
    spmd
        addpath(sourceDir);
        runShard(mode,outputDir,sourceDir,labindex,numlabs);
    end
    summary=runShard(mode,outputDir,sourceDir,1,1);
else
    summary=runShard(mode,outputDir,sourceDir,1,1);
end
end

function summary=runShard(mode,outputDir,sourceDir,shardIndex,shardCount)
assert(exist('linprog','file')==2,'RQ4:MissingSolver','Optimization Toolbox is required.');
assert(exist('har_chord_mex','file')==3,'RQ4:MissingMex', ...
    'Compile har_chord_mex.c with mex(''-R2018a'',''har_chord_mex.c'') for this MATLAB platform and add it to the path.');

% RQ1 is a script with local functions. Expose those exact functions from an
% isolated copy, so the split, sampler, caches and query rule stay in sync.
source = fileread(fullfile(sourceDir,'RQ1_Configuration_Selection.m'));
kernelDir = tempname;
mkdir(kernelDir);
writeKernel(source,kernelDir);
addpath(kernelDir);
kernelCleanup = onCleanup(@()removeKernel(kernelDir));
[cfg,configs,readInput,runRepeat,checkProtocol] = RQ4NsExperimentKernel();
cfg.useMexSampler = true;
checkProtocol(cfg);
cfg.useParallel = false;
cfg.dataDir = fullfile(sourceDir,'Datasets');
cfg.scriptDir = sourceDir;
cfg.outputDir = outputDir;
config = configs(strcmp({configs.Name},'AVG--TP--TC'));
assert(isscalar(config),'RQ4:MissingStrategy','Expected exactly one AVG--TP--TC configuration.');
if strcmp(mode,'smoke'), cfg.chainDraws = 5000; end
sampleSizes = [500,2000,5000];
assert(all(mod(cfg.chainDraws,sampleSizes/cfg.nChains)==0), ...
    'RQ4:Thinning','Each retained count must divide the production length per chain.');

oldRng = rng;
rngCleanup = onCleanup(@()rng(oldRng));
oldThreads = maxNumCompThreads(1);
threadCleanup = onCleanup(@()maxNumCompThreads(oldThreads));
inputs = cell(numel(cfg.dataFiles),1);
for d = 1:numel(inputs)
    [X,y] = readInput(fullfile(cfg.dataDir,cfg.dataFiles{d}));
    [~,name] = fileparts(cfg.dataFiles{d});
    inputs{d} = struct('X',X,'y',y,'Dataset',name);
end

jobCount = numel(inputs)*cfg.numRepeats;
jobIds = 1:jobCount;
if ~strcmp(mode,'full'), jobIds = 1:cfg.numRepeats:jobCount; end
jobs = cell(size(jobIds));
protocol = struct('Mode',mode,'Configuration',cfg,'SampleSizes',sampleSizes,'Strategy',config);
for k = shardIndex:shardCount:numel(jobIds)
    id = jobIds(k);
    d = ceil(id/cfg.numRepeats);
    r = mod(id-1,cfg.numRepeats)+1;
    checkpoint = fullfile(outputDir,sprintf('paired_%s_%02d.mat',inputs{d}.Dataset,r));
    if isfile(checkpoint)
        existing = load(checkpoint,'record');
        record = existing.record;
        assert(isequal(record.Protocol,protocol),'RQ4:CheckpointMismatch', ...
            'Checkpoint settings differ. Use a separate output directory: %s',checkpoint);
    else
        record = runPair(inputs{d},d,r,protocol,runRepeat);
        temporary = [tempname(outputDir),'.mat'];
        save(temporary,'record');
        % Keep interrupted writes out of the checkpoint file.
        options = javaArray('java.nio.file.CopyOption',1);
        options(1) = javaMethod('valueOf','java.nio.file.StandardCopyOption','ATOMIC_MOVE');
        staged = javaObject('java.io.File',temporary);
        completed = javaObject('java.io.File',checkpoint);
        javaMethod('move','java.nio.file.Files',staged.toPath(),completed.toPath(),options);
    end
    jobs{k} = record;
end
summary = table();
if shardCount==1
    summary = writeResults(jobs,protocol,outputDir);
end
end

function record = runPair(input,d,r,protocol,runRepeat)
cfg = protocol.Configuration;
sizes = protocol.SampleSizes;
experiments = cell(1,numel(sizes));
% Rotate the timed order equally over the 30 repetitions.
for i = circshift(1:numel(sizes),[0,mod(r-1,numel(sizes))])
    cfg.Ns = sizes(i);
    started = tic;
    job = runRepeat(input,d,r,protocol.Strategy,cfg,[]);
    seconds = toc(started);
    assert(job.Success,'RQ4:Incomplete','%s repetition %d, Ns=%d (%s): %s', ...
        input.Dataset,r,cfg.Ns,fieldOrEmpty(job,'ErrorID'),fieldOrEmpty(job,'ErrorMessage'));
    queries = vertcat(job.QueryIDs{:});
    assert(numel(unique(queries))==9 && all(ismember(queries,job.PoolIDs)) && ...
        ~any(ismember(queries,job.TestIDs)), 'RQ4:Budget','Expected nine distinct pool queries.');
    assert(sum(job.SampleFits)==job.FittedStates && job.SampleFits(1)>0, ...
        'RQ4:SamplingAudit','Fitted-state counts do not match the executed chains.');
    experiments{i} = struct('Seconds',seconds,'Job',job);
    fprintf('%s repeat %02d, Ns=%d: %d actual and %d hypothetical fits in %.1f s.\n', ...
        input.Dataset,r,cfg.Ns,job.SampleFits(1),job.SampleFits(2),seconds);
end
reference = experiments{2}.Job;
for i = 1:numel(experiments)
    run = experiments{i}.Job;
    assert(isequal(run.ReferenceIDs,reference.ReferenceIDs) && isequal(run.PoolIDs,reference.PoolIDs) && ...
        isequal(run.TestIDs,reference.TestIDs) && isequal(run.FeedbackSeeds,reference.FeedbackSeeds), ...
        'RQ4:Pairing','Paired runs have different initial splits or feedback seeds.');
end
record = struct('Protocol',protocol,'Dataset',input.Dataset,'DatasetID',d, ...
    'Repeat',r,'Experiments',{experiments});
end

function value = fieldOrEmpty(data,name)
value = '';
if isfield(data,name), value = data.(name); end
end

function summary = writeResults(jobs,protocol,outputDir)
rows = cell(numel(jobs)*numel(protocol.SampleSizes),1);
index = 0;
for k = 1:numel(jobs)
    for i = 1:numel(protocol.SampleSizes)
        result = jobs{k}.Experiments{i};
        roundErrors = result.Job.OMAE;
        index = index+1;
        rows{index} = struct('Dataset',string(jobs{k}.Dataset), ...
            'Repeat',jobs{k}.Repeat,'Ns',protocol.SampleSizes(i), ...
            'OMAE3',roundErrors(1),'OMAE6',roundErrors(2),'OMAE9',roundErrors(3), ...
            'AOMAE',result.Job.AOMAE,'Seconds',result.Seconds, ...
            'ActualFits',result.Job.SampleFits(1),'HypotheticalFits',result.Job.SampleFits(2));
    end
end
raw = struct2table(vertcat(rows{:}));
writetable(raw,fullfile(outputDir,'paired_results.csv'));
save(fullfile(outputDir,'paired_results.mat'),'jobs','protocol','raw');
summary = table();
if strcmp(protocol.Mode,'full'), summary=writeSummary(raw,protocol,outputDir); end
end

function summary=writeSummary(raw,protocol,outputDir)
cfg=protocol.Configuration;
stream = RandStream('mt19937ar','Seed',cfg.bootstrapSeed);
alpha = (1-cfg.confidenceLevel)/2;
names = unique(raw.Dataset,'stable');
summaries = cell(numel(names)*numel(protocol.SampleSizes),1);
index = 0;
for d = 1:numel(names)
    dataset = raw(raw.Dataset==names(d),:);
    reference = sortrows(dataset(dataset.Ns==2000,:),'Repeat');
    assert(height(reference)==cfg.numRepeats,'RQ4:Incomplete','The default runs are incomplete.');
    draw = randi(stream,cfg.numRepeats,cfg.numRepeats,cfg.bootstrapReplicates);
    for ns = protocol.SampleSizes
        selected = sortrows(dataset(dataset.Ns==ns,:),'Repeat');
        assert(isequal(selected.Repeat,reference.Repeat),'RQ4:Pairing','Missing paired repeats.');
        aom = selected.AOMAE-reference.AOMAE;
        final = selected.OMAE9-reference.OMAE9;
        aomBootstrap = mean(aom(draw),1);
        finalBootstrap = mean(final(draw),1);
        index = index+1;
        summaries{index} = struct('Dataset',names(d),'Ns',ns,'AOMAE',mean(selected.AOMAE), ...
            'FinalOMAE',mean(selected.OMAE9),'DeltaAOMAE',mean(aom), ...
            'DeltaAOMAELower95',empiricalQuantile(aomBootstrap,alpha), ...
            'DeltaAOMAEUpper95',empiricalQuantile(aomBootstrap,1-alpha), ...
            'DeltaFinalOMAE',mean(final), ...
            'DeltaFinalOMAELower95',empiricalQuantile(finalBootstrap,alpha), ...
            'DeltaFinalOMAEUpper95',empiricalQuantile(finalBootstrap,1-alpha), ...
            'MeanSeconds',mean(selected.Seconds));
    end
end
summary = struct2table(vertcat(summaries{:}));
writetable(summary,fullfile(outputDir,'summary.csv'));
disp(summary);
end

function q=empiricalQuantile(values,p)
values=sort(values(:));
index=1+(numel(values)-1)*p;
a=floor(index); b=ceil(index);
q=values(a)+(index-a)*(values(b)-values(a));
end

function writeKernel(source,folder)
settings = extractBefore(extractAfter(source,'%% Settings'),'%% Data');
functions = extractAfter(source,'%% Configurations');
assert(contains(settings,'cfg.dataFiles') && contains(functions,'function job=runPairedRepeat'), ...
    'RQ4:SourceLayout','The configuration-selection source layout has changed.');
functions = replaceOnce(functions,"    context.BatchCache('__hits__')=0;", ...
    "    context.BatchCache('__hits__')=0;" + newline + ...
    "    context.SampleAudit=containers.Map({'Fits'},{[0,0]});");
roundMessage = "send(queue,struct('Kind','round','Count',1,'Dataset',input.Dataset,'Repeat',r,'Config',c,'ConfigName',configs(c).Name,'Round',t));";
functions = replaceOnce(functions,roundMessage,"if ~isempty(queue), " + roundMessage + " end");
functions = replaceOnce(functions,"    job.FittedStates=calls; job.CacheHits=hits;", ...
    "    job.FittedStates=calls; job.CacheHits=hits; job.SampleFits=context.SampleAudit('Fits');");
functions = replaceOnce(functions,"        audits{ch}=audit;", ...
    "        assert(audit.StoredDraws==perChain && audit.StorageThin==cfg.chainDraws/perChain && " + ...
    "audit.ContinuousDraws==cfg.chainDraws && audit.BurnIn==cfg.burnIn,'RQ4:SamplerSchedule','Unexpected sampler schedule.');" + newline + ...
    "        audits{ch}=audit;");
functions = replaceOnce(functions,"    modelCachePut(context.ModelCache,key,modelEntry,cfg.modelCacheMB*1024^2);", ...
    "    modelCachePut(context.ModelCache,key,modelEntry,cfg.modelCacheMB*1024^2);" + newline + ...
    "    fits=context.SampleAudit('Fits'); slot=1+~isRealState; fits(slot)=fits(slot)+1; context.SampleAudit('Fits')=fits;");

file = fullfile(folder,'RQ4NsExperimentKernel.m');
fid = fopen(file,'w');
assert(fid>0,'RQ4:WriteKernel','Could not write the isolated experiment kernel.');
closer = onCleanup(@()fclose(fid));
fprintf(fid,'%s\n%s\n%s\n%s\n%s\n%s\n', ...
    'function [cfg,configs,readInput,runRepeat,checkProtocol] = RQ4NsExperimentKernel', ...
    settings,'configs=makeConfigurations(cfg);', ...
    'readInput=@readData; runRepeat=@runPairedRepeat; checkProtocol=@runProtocolSelfTests;', ...
    'end', functions);
end

function text = replaceOnce(text,original,replacement)
assert(count(text,original)==1,'RQ4:SourceLayout','Expected one matching statement in the RQ1 kernel.');
text = char(replace(string(text),original,replacement));
end

function removeKernel(folder)
clear RQ4NsExperimentKernel;
rmpath(folder);
rmdir(folder,'s');
end
